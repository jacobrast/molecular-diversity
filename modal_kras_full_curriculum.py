"""Reproduce the staged Qwen curriculum with a batched Uni-Dock verifier."""

from datetime import datetime, timedelta, timezone
import gc
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter, sleep
from types import SimpleNamespace

import modal

from modal_kras_curriculum import CHECKPOINTS, IMAGE, ROOT, digest
from molrl.model_cache import MOUNT_PATH, VOLUME_NAME


RUNS = Path('kras_full_curriculum')
TIMEOUT = 4 * 60 * 60
RECOVERY_TRAIN_TIMEOUT = 35 * 60
RECOVERY_EVAL_TIMEOUT = 90 * 60
RECOVERY_CONTROLLER_TIMEOUT = RECOVERY_TRAIN_TIMEOUT + RECOVERY_EVAL_TIMEOUT + 5 * 60
EVALUATION_GPU = 'A100-40GB'
SEEDS = ('A', 'B')
PREFIXES = (8, 16, 32, 64)
CUTOFFS = (-8.5, -9.0, -10.0, -11.0)
CALIBRATION_CUTOFFS = (-9.0, -8.5, -8.0, -7.5)
app = modal.App('kras-qwen4b-full-curriculum')
WORKER_IMAGE = IMAGE.add_local_python_source('modal_kras_curriculum')
WORKER_VOLUMES = {MOUNT_PATH: modal.Volume.from_name(VOLUME_NAME).read_only(), '/ppo-checkpoints': CHECKPOINTS}


def choose_cutoff(curve):
    for cutoff in CALIBRATION_CUTOFFS:
        result = curve[str(cutoff)]
        if result['hit_rollouts'] >= 4 and result['hit_scaffolds'] >= 4:
            return cutoff
    raise RuntimeError(f'No calibration cutoff reached four rollouts and four scaffolds: {curve}')


def plan(run_id):
    from run_kras_docking_followup import load

    prior = load(ROOT / 'results/task_aware_curriculum_20261118_v1/protocol.json')
    needle_root = ROOT / 'results/qwen4b_needle_diversity_20261120_v1'
    needle = load(needle_root / 'protocol.json')
    benchmark = load(ROOT / 'results/kras_qwen4b_diversity_long_rollout_20261121_v1/protocol.json')
    rdkit = {}
    for seed in SEEDS:
        local = needle_root / 'remote/diversity' / f'seed-{seed}'
        rdkit[seed] = {
            'path': f'/ppo-checkpoints/{needle_root.name}/diversity/seed-{seed}/adapter',
            'sha256': digest(local / 'adapter/adapter_model.safetensors'),
            'fingerprint': load(local / 'summary.json')['final_fingerprint'],
        }
    return {
        'run_id': run_id, 'model': prior['model'], 'revision': prior['revision'],
        'prompt': benchmark['prompt'], 'format_adapter': prior['source_smiles'], 'rdkit_adapters': rdkit,
        'ppo_settings': {**prior['settings'], 'rollout_progress_interval': 5, 'replay_logit_chunk_size': 32},
        'ppo_seed': prior['training_seeds'], 'initialization_seed': prior['initialization_seed'],
        'ppo_schedule': ['validity'] * 3 + ['shaping'] * 3 + ['qualification'] * 12,
        'branch_settings': {**needle['settings'], 'completion_cap': 96},
        'branch_seed': needle['training_seeds'], 'calibration_seed': 22191406,
        'calibration_rule': {'cutoffs': CALIBRATION_CUTOFFS, 'minimum_hit_rollouts': 4, 'minimum_hit_scaffolds': 4,
                             'episodes': 8, 'queries': 20},
        'evaluation_seeds': {'A': 22914006, 'B': 22924006},
        'evaluation_episodes': 16, 'evaluation_queries': 64, 'evaluation_prefixes': PREFIXES,
        'evaluation_cutoffs': CUTOFFS, 'training_seed_workers': SEEDS, 'worker_timeout_seconds': TIMEOUT,
        'source_sha256': {name: digest(ROOT / name) for name in (
            'modal_kras_full_curriculum.py', 'modal_kras_curriculum.py', 'run_kras_docking_followup.py',
            'src/molrl/kras_curriculum.py', 'src/molrl/needle_diversity.py',
            'src/molrl/string_curriculum.py', 'src/molrl/string_curriculum_train.py')},
    }


def load_policy(model_path, adapter, settings):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from molrl.needle_diversity import Policy

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={'': 'cuda'}, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.eval()
    return Policy(model, tokenizer, settings)


def publish(folder, seed, **values):
    values = {'seed': seed, **values}
    with (folder / 'events.jsonl').open('a') as handle:
        handle.write(json.dumps(values, allow_nan=False) + '\n')
    CHECKPOINTS.commit()
    print(json.dumps(values, allow_nan=False), flush=True)


def load_verifier():
    from run_kras_docking_followup import DockingEngine

    verifier = DockingEngine()
    verifier.initialize()
    reference = verifier.reference()
    if abs(reference['score'] + 11.916) > 0.05:
        raise RuntimeError(f'MRTX1133 Fast score deviates from the reference: {reference["score"]}')
    return verifier, reference


def release_cached_cuda_memory():
    import torch

    # Make unused generation allocations available to the Uni-Dock process.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < 1024 ** 3:
        raise RuntimeError(f'Only {free // 1024 ** 2} MiB free before Uni-Dock after releasing the cache')


def evaluate_arm(folder, seed, protocol, sampler, summary, arm):
    from molrl.kras_curriculum import measure
    from run_kras_docking_followup import write

    cutoff = summary['calibration']['cutoff']
    partial = folder / 'evaluation' / f'{arm}.partial.json'

    def checkpoint(step, chains, timing):
        if step % 8:
            return
        write(partial, {'complete_steps': step, 'timing': timing, 'rollouts': chains})
        publish(folder, seed, stage='evaluation-progress', arm=arm, proposals_per_rollout=step,
                **measure(chains, cutoff))

    chains, timing = sampler.collect(protocol['evaluation_episodes'], protocol['evaluation_queries'],
                                     protocol['evaluation_seeds'][seed], cutoff,
                                     before_scoring=release_cached_cuda_memory, after_step=checkpoint)
    metrics = {str(depth): {str(c): measure([chain[:depth] for chain in chains], c)
                            for c in sorted(set(CUTOFFS + (cutoff,)))} for depth in PREFIXES}
    write(folder / 'evaluation' / f'{arm}.json', {'metrics': metrics, 'timing': timing, 'rollouts': chains})
    partial.unlink(missing_ok=True)
    summary['evaluation'][arm] = {'metrics': metrics, 'timing': timing}
    write(folder / 'summary.json', summary)
    publish(folder, seed, stage='evaluation', arm=arm, depth64=metrics['64'])


@app.function(image=WORKER_IMAGE, gpu='A10', cpu=4, memory=16384, timeout=TIMEOUT, retries=0,
              max_containers=2, scaledown_window=2, volumes=WORKER_VOLUMES)
def run_seed(protocol, seed, calibration=None):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    from molrl.kras_curriculum import DockingBatcher, DockingPPO, Rollouts, measure
    from molrl.model_cache import checkpoint_directory
    from molrl.string_curriculum_train import fingerprint, run as run_ppo
    from run_kras_docking_followup import write

    start = perf_counter()
    deadline = datetime.now(timezone.utc) + timedelta(seconds=protocol['worker_timeout_seconds'] - 60)
    folder = Path('/ppo-checkpoints') / RUNS / protocol['run_id'] / f'seed-{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / 'protocol.json', protocol)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = protocol['format_adapter']
    archived = protocol['rdkit_adapters'][seed]
    format_path, archive_path = Path(source['remote_directory']), Path(archived['path'])
    for path, expected in ((format_path, source['sha256']), (archive_path, archived['sha256'])):
        if digest(path / 'adapter_model.safetensors') != expected:
            raise RuntimeError(f'Archived adapter hash mismatch for {path}')
    model_path = checkpoint_directory(protocol['model'], protocol['revision'])
    if not (model_path / '.molrl-ready').is_file():
        raise RuntimeError('Pinned Qwen snapshot is missing')
    verifier, reference = load_verifier()
    batcher = DockingBatcher(verifier, reference['connectivity'])
    prompt = protocol['prompt']
    cfg = protocol['branch_settings']
    recovery = protocol.get('recovery')

    def event(**values):
        publish(folder, seed, **values)

    if calibration is None:
        calibration_settings = {**cfg, 'completion_cap': protocol['ppo_settings']['max_new_tokens']}
        policy = load_policy(model_path, format_path, calibration_settings)
        if fingerprint(get_peft_model_state_dict(policy.model)) != source['adapter_fingerprint']:
            raise RuntimeError('SMILES-format starting adapter fingerprint differs')
        sampler = Rollouts(policy, verifier, reference, prompt, batcher=batcher)
        rule = protocol['calibration_rule']
        chains, timing = sampler.collect(rule['episodes'], rule['queries'], protocol['calibration_seed'], -9.0)
        curve = {str(c): measure(chains, c) for c in CALIBRATION_CUTOFFS}
        write(folder / 'calibration-traces.json', {'curve': curve, 'timing': timing, 'rollouts': chains})
        calibration = {'cutoff': choose_cutoff(curve), 'curve': curve, 'timing': timing}
        del sampler, policy
        gc.collect()
        torch.cuda.empty_cache()
    cutoff = calibration['cutoff']
    if cutoff != choose_cutoff(calibration['curve']):
        raise RuntimeError('Received calibration does not match its frozen cutoff rule')
    write(folder / 'calibration.json', calibration)
    if not recovery:
        event(stage='calibrated', cutoff=cutoff, measured=calibration['curve'][str(cutoff)])

    ppo_protocol = {
        'model': protocol['model'], 'revision': protocol['revision'], 'seed': protocol['ppo_seed'][seed],
        'initialization_seed': protocol['initialization_seed'], 'deadline_utc': deadline.isoformat(),
        'settings': protocol['ppo_settings'], 'baseline_evaluations': [],
        'phases': [{'name': 'staged', 'stage': 'qualification', 'reset': True,
                    'adapter_path': str(format_path), 'adapter_file_sha256': source['sha256'],
                    'updates': 18, 'training_stages': protocol['ppo_schedule'],
                    'checkpoints': [3, 6, 12, 18], 'evaluation_plan': {}}],
    }
    write(folder / 'ppo-protocol.json', ppo_protocol)

    def publish_ppo(info):
        if info['kind'] != 'update':
            event(stage='ppo', **info)
            return
        row = info['row']
        attempt_rows = [episode['rows'] for episode in row['episodes']]
        stats = measure(attempt_rows, cutoff)
        event(stage='ppo-update', update=row['update'], reward_stage=row['stage'],
              seconds=row['seconds'], optimizer_steps=row['optimizer_steps'], **stats)

    ppo_root = folder / 'ppo'
    if recovery:
        predecessor = folder.parents[1] / recovery['run_id'] / f'seed-{seed}'
        original = json.loads((predecessor / 'summary.json').read_text())
        expected = recovery['checkpoints'][seed]
        if original['calibration'] != calibration or original['evaluation'] or set(original['adapters']) != {'diversity'}:
            raise RuntimeError('Recovery expects the saved diversity checkpoint and no completed evaluation')
        for label, path in (
            ('staged', predecessor / 'ppo/adapters/staged/update-18/adapter_model.safetensors'),
            ('diversity', predecessor / 'diversity/adapter/adapter_model.safetensors'),
        ):
            if digest(path) != expected[label]['sha256']:
                raise RuntimeError(f'Changed recovery input: {label} seed {seed}')
        ppo_root.mkdir()
        shutil.copytree(predecessor / 'ppo/adapters', ppo_root / 'adapters')
        shutil.copy2(predecessor / 'ppo/training_summary.json', ppo_root / 'training_summary.json')
        shutil.copytree(predecessor / 'diversity', folder / 'diversity')
        shutil.copy2(predecessor / 'events.jsonl', folder / 'events.jsonl')
        shutil.copy2(predecessor / 'ppo-protocol.json', folder / 'ppo-protocol.json')
        if seed == 'A':
            shutil.copy2(predecessor / 'calibration-traces.json', folder / 'calibration-traces.json')
        event(stage='resumed', source=recovery['run_id'])
        ppo_result = original['ppo']
    else:
        ppo = run_ppo(ppo_protocol, model_path, ppo_root, publish_ppo,
                      task_api=DockingPPO(batcher, prompt, cutoff))
        if ppo['status'] != 'complete' or ppo['phases']['staged']['updates'] != 18:
            return {'seed': seed, 'status': ppo['status']}
        ppo_result = ppo['phases']['staged']
    staged = ppo_root / 'adapters/staged/update-18'
    if ppo_result['phase_initial_hash'] != source['adapter_fingerprint']:
        raise RuntimeError('PPO started from an unexpected adapter')
    gc.collect()
    torch.cuda.empty_cache()
    policy = load_policy(model_path, staged, cfg)
    staged_state = load_file(staged / 'adapter_model.safetensors')
    if fingerprint(get_peft_model_state_dict(policy.model)) != ppo_result['final_hash']:
        raise RuntimeError('PPO endpoint did not reload faithfully')
    sampler = Rollouts(policy, verifier, reference, prompt, batcher=batcher)
    summary = {'seed': seed, 'status': 'running', 'calibration': calibration, 'reference': reference,
               'ppo': ppo_result, 'updates': {}, 'evaluation': {}, 'adapters': {}}

    if recovery:
        summary['updates'].update(original['updates'])
        summary['adapters'].update(original['adapters'])
        write(folder / 'summary.json', summary)

    if not recovery:
        (folder / 'evaluation').mkdir()
    for arm, bonus in (('diversity', cfg['diversity_weight']), ('task-only', 0.0)):
        if recovery and arm == 'diversity':
            continue
        set_peft_model_state_dict(policy.model, staged_state)
        optimizer = torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad],
                                      lr=cfg['learning_rate'], weight_decay=0.0)
        branch = folder / arm
        branch.mkdir()
        history = []
        for update in range(1, cfg['updates'] + 1):
            chains, timing = sampler.collect(cfg['training_episodes_per_update'], cfg['queries'],
                                             protocol['branch_seed'][seed] + 10000 * update, cutoff, bonus,
                                             history_horizon=cfg['horizon'], family_margin=0.0,
                                             before_scoring=release_cached_cuda_memory if recovery else None)
            update_start = perf_counter()
            stats = policy.update([SimpleNamespace(rows=chain) for chain in chains], optimizer)
            data = {'update': update, **timing, **measure(chains, cutoff), **stats,
                    'update_seconds': perf_counter() - update_start,
                    'qualifying_new_families': sum(row['new_near_family'] for chain in chains for row in chain)}
            history.append(data)
            write(branch / f'update-{update:02}.json', {'data': data, 'rollouts': chains})
            event(stage='branch-update', arm=arm, **data)
        policy.model.peft_config['default'].base_model_name_or_path = protocol['model']
        policy.model.peft_config['default'].revision = protocol['revision']
        policy.model.save_pretrained(branch / 'adapter', safe_serialization=True)
        summary['adapters'][arm] = {'fingerprint': fingerprint(get_peft_model_state_dict(policy.model)),
                                    'sha256': digest(branch / 'adapter/adapter_model.safetensors')}
        summary['updates'][arm] = history
        write(folder / 'summary.json', summary)
        event(stage='saved-adapter', arm=arm, **summary['adapters'][arm])
        del optimizer
        if not recovery:
            evaluate_arm(folder, seed, protocol, sampler, summary, arm)

    if recovery:
        summary.update(status='trained', training_elapsed_seconds=perf_counter() - start)
        write(folder / 'summary.json', summary)
        event(stage='training-complete', elapsed_seconds=summary['training_elapsed_seconds'], gpu=reference['gpu'])
        return summary

    set_peft_model_state_dict(policy.model, load_file(archive_path / 'adapter_model.safetensors'))
    if fingerprint(get_peft_model_state_dict(policy.model)) != archived['fingerprint']:
        raise RuntimeError('RDKit baseline fingerprint differs from the saved result')
    evaluate_arm(folder, seed, protocol, sampler, summary, 'rdkit')
    summary.update(status='complete', elapsed_seconds=perf_counter() - start)
    write(folder / 'summary.json', summary)
    event(stage='complete', elapsed_seconds=summary['elapsed_seconds'])
    return summary


@app.function(image=WORKER_IMAGE, gpu=EVALUATION_GPU, cpu=4, memory=16384, timeout=RECOVERY_EVAL_TIMEOUT,
              retries=0, max_containers=2, scaledown_window=2, volumes=WORKER_VOLUMES)
def evaluate_seed(protocol, seed):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    from molrl.kras_curriculum import Rollouts
    from molrl.model_cache import checkpoint_directory
    from molrl.string_curriculum_train import fingerprint
    from run_kras_docking_followup import load, write

    started = perf_counter()
    CHECKPOINTS.reload()
    folder = Path('/ppo-checkpoints') / RUNS / protocol['run_id'] / f'seed-{seed}'
    summary = load(folder / 'summary.json')
    if summary['status'] != 'trained' or set(summary['adapters']) != {'task-only', 'diversity'}:
        raise RuntimeError(f'Seed {seed} has no complete matched training checkpoints')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    verifier, reference = load_verifier()
    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    if 'A100' not in reference['gpu'] or total_gib < 36:
        raise RuntimeError(f'Unexpected evaluation device: {reference["gpu"]}, {total_gib:.1f} GiB')
    model_path = checkpoint_directory(protocol['model'], protocol['revision'])
    if not (model_path / '.molrl-ready').is_file():
        raise RuntimeError('Pinned Qwen snapshot is missing')
    archived = protocol['rdkit_adapters'][seed]
    arms = {'task-only': (folder / 'task-only/adapter', summary['adapters']['task-only']),
            'diversity': (folder / 'diversity/adapter', summary['adapters']['diversity']),
            'rdkit': (Path(archived['path']), archived)}
    for arm, (path, expected) in arms.items():
        if digest(path / 'adapter_model.safetensors') != expected['sha256']:
            raise RuntimeError(f'Changed {arm} checkpoint for seed {seed}')
    policy = load_policy(model_path, arms['task-only'][0], protocol['branch_settings'])
    sampler = Rollouts(policy, verifier, reference, protocol['prompt'])
    (folder / 'evaluation').mkdir()
    summary['evaluation_reference'] = reference
    publish(folder, seed, stage='evaluation-started', gpu=reference['gpu'], memory_gib=total_gib)
    for arm, (path, expected) in arms.items():
        set_peft_model_state_dict(policy.model, load_file(path / 'adapter_model.safetensors'))
        if fingerprint(get_peft_model_state_dict(policy.model)) != expected['fingerprint']:
            raise RuntimeError(f'{arm} evaluation checkpoint did not reload faithfully')
        evaluate_arm(folder, seed, protocol, sampler, summary, arm)
    summary['evaluation_elapsed_seconds'] = perf_counter() - started
    summary.update(status='complete', elapsed_seconds=summary['training_elapsed_seconds'] + summary['evaluation_elapsed_seconds'])
    write(folder / 'summary.json', summary)
    publish(folder, seed, stage='complete', elapsed_seconds=summary['elapsed_seconds'])
    return summary


@app.function(image=WORKER_IMAGE, cpu=0.125, memory=512, timeout=RECOVERY_CONTROLLER_TIMEOUT,
              retries=0, max_containers=1, scaledown_window=2, volumes={'/ppo-checkpoints': CHECKPOINTS})
def run_recovery(protocol, calibration):
    from run_kras_docking_followup import write

    folder = Path('/ppo-checkpoints') / RUNS / protocol['run_id']
    folder.mkdir(parents=True, exist_ok=True)
    paths = folder / 'recovery-calls.json'
    worker = run_seed.with_options(timeout=RECOVERY_TRAIN_TIMEOUT)
    training = {seed: worker.spawn(protocol, seed, calibration) for seed in SEEDS}
    calls = {'training': {seed: call.object_id for seed, call in training.items()}, 'evaluation': {}}
    write(paths, calls)
    CHECKPOINTS.commit()
    ready, errors = [], {}
    for seed, call in training.items():
        try:
            result = call.get()
            if result['status'] != 'trained':
                raise RuntimeError(f'Unexpected training state: {result["status"]}')
            ready.append(seed)
        except Exception as error:
            errors[seed] = f'Training: {error}'[:1000]

    evaluation = {seed: evaluate_seed.spawn(protocol, seed) for seed in ready}
    calls['evaluation'] = {seed: call.object_id for seed, call in evaluation.items()}
    write(paths, calls)
    CHECKPOINTS.commit()
    results = {}
    for seed, call in evaluation.items():
        try:
            results[seed] = call.get()
        except Exception as error:
            errors[seed] = f'Evaluation: {error}'[:1000]
    return {'results': results, 'errors': errors}


def recovery_input(protocol, previous):
    from run_kras_docking_followup import load

    original = load(previous / 'protocol.json')
    current = json.loads(json.dumps(protocol))
    ignored = {'run_id', 'source_sha256'}
    for name in original.keys() - ignored:
        if original[name] != current.get(name):
            raise RuntimeError(f'Recovery would change the original protocol field {name}')
    verified = load(previous / 'partial_verification.json')
    for seed, checks in verified.items():
        source = previous / 'remote' / f'seed-{seed}'
        for arm, part in (('staged', 'ppo/adapters/staged/update-18'), ('diversity', 'diversity/adapter')):
            if digest(source / part / 'adapter_model.safetensors') != checks[arm]['sha256']:
                raise RuntimeError(f'Checkpoint hash mismatch for {arm} seed {seed}')
    protocol['recovery'] = {'run_id': original['run_id'], 'checkpoints': verified, 'training_gpu': 'A10',
                            'evaluation_gpu': EVALUATION_GPU, 'evaluation_timeout_seconds': RECOVERY_EVAL_TIMEOUT}
    protocol['worker_timeout_seconds'] = RECOVERY_TRAIN_TIMEOUT
    return load(previous / 'calibration.json')


@app.local_entrypoint()
def main(run_id: str, resume_from: str = ''):
    from modal.exception import TimeoutError as ModalTimeout
    from molrl.modal_resource_guard import register, require_capacity
    from run_kras_docking_followup import write

    for name in (run_id, resume_from) if resume_from else (run_id,):
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,49}', name):
            raise ValueError('Choose a unique lowercase run ID')
    cli = ROOT / '.venv/bin/modal'
    if require_capacity(ROOT, json.loads(subprocess.check_output([cli, 'app', 'list', '--json'], timeout=25))):
        raise RuntimeError('Both A10 slots are required for the two parallel seeds')
    protocol = plan(run_id)
    run_root = ROOT / 'results' / RUNS
    calibration = recovery_input(protocol, run_root / resume_from) if resume_from else None
    folder = run_root / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / 'protocol.json', protocol)
    for name, expected in protocol['source_sha256'].items():
        source = ROOT / name
        if digest(source) != expected:
            raise RuntimeError(f'Source changed while freezing run: {name}')
        copy = folder / 'frozen_source' / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, copy)
    if resume_from:
        write(folder / 'calibration.json', calibration)
        call = run_recovery.spawn(protocol, calibration)
        write(folder / 'launch.json', {'app_id': app.app_id, 'recovery': call.object_id})
        register(ROOT, app.app_id, call.object_id, 'kras-curriculum-a100-recovery')
        print(f'Recovery call {call.object_id}; A10 training and {EVALUATION_GPU} evaluation.', flush=True)
        recovery = call.get()
        for seed, result in recovery['results'].items():
            write(folder / f'seed-{seed}-summary.json', result)
        if recovery['errors']:
            raise RuntimeError(json.dumps(recovery['errors']))
        return

    first = run_seed.spawn(protocol, 'A')
    launch = {'app_id': app.app_id, 'A': first.object_id}
    write(folder / 'launch.json', launch)
    register(ROOT, app.app_id, first.object_id, 'kras-full-curriculum')
    print(f'Seed A call {first.object_id}.', flush=True)

    calibration_path = f'/{RUNS}/{run_id}/seed-A/calibration.json'
    while calibration is None:
        try:
            calibration = json.loads(b''.join(CHECKPOINTS.read_file(calibration_path)))
            break
        except FileNotFoundError:
            try:
                first.get(timeout=0)
            except (ModalTimeout, TimeoutError):
                sleep(12)
            else:
                raise RuntimeError('Seed A ended before publishing calibration')
    write(folder / 'calibration.json', calibration)
    second = run_seed.spawn(protocol, 'B', calibration)
    launch['B'] = second.object_id
    write(folder / 'launch.json', launch)
    print(f'Seed B call {second.object_id}; fixed training cutoff {calibration["cutoff"]}.', flush=True)

    errors = []
    for seed, call in zip(SEEDS, (first, second), strict=True):
        try:
            write(folder / f'seed-{seed}-summary.json', call.get())
        except Exception as error:
            errors.append(f'{seed}: {error}')
    if errors:
        raise RuntimeError('\n'.join(errors))


if __name__ == '__main__':
    print(json.dumps(plan('local-preview'), indent=2))
