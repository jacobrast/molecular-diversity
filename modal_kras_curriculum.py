"""Run a bounded Qwen/Uni-Dock training pilot on a single Modal A10."""

from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter
from types import SimpleNamespace

import modal

from molrl.model_cache import MOUNT_PATH, VOLUME_NAME
from run_kras_docking_followup import BASE_IMAGE as DOCKING_IMAGE


ROOT = Path(__file__).resolve().parent
RUNS = Path('kras_curriculum_pilot')
ARCHIVE = ROOT / 'results/kras_qwen4b_diversity_long_rollout_20261121_v1/protocol.json'
TIMEOUT = 1800
IMAGE = (DOCKING_IMAGE.pip_install('torch==2.8.0', index_url='https://download.pytorch.org/whl/cu128')
         .pip_install('transformers==4.57.6', 'peft==0.17.1', 'accelerate==1.10.1', 'PyYAML==6.0.3')
         .add_local_python_source('molrl', 'run_kras_docking_followup'))
CHECKPOINTS = modal.Volume.from_name('molrl-ppo-checkpoints')
app = modal.App('kras-qwen4b-curriculum-pilot')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def plan(arm='diversity'):
    if arm not in ('diversity', 'task-only'):
        raise ValueError('Arm must be diversity or task-only')
    archive = json.loads(ARCHIVE.read_text())
    return {
        'source': archive['settings'], 'prompt': archive['prompt'], 'arm': arm,
        'training_cutoffs': [-9.0, -10.0, -11.0], 'episodes': 8, 'queries': 8,
        'evaluation_cutoffs': [-9.0, -10.0, -11.0], 'evaluation_seed': 17032126,
        'training_seed': 17032026, 'completion_cap': 96, 'generation_batch': 8,
        'gradient_microbatch': 2, 'learning_rate': 0.00005, 'family_similarity': 0.55,
        'diversity_weight': 0.25 if arm == 'diversity' else 0.0,
        'source_sha256': {path: digest(ROOT / path) for path in (
            'modal_kras_curriculum.py', 'run_kras_docking_followup.py',
            'src/molrl/kras_curriculum.py', 'src/molrl/needle_diversity.py')},
    }


@app.function(image=IMAGE, gpu='A10', cpu=4, memory=16384, timeout=TIMEOUT, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={MOUNT_PATH: modal.Volume.from_name(VOLUME_NAME).read_only(), '/ppo-checkpoints': CHECKPOINTS})
def train(protocol, run_id):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from molrl.kras_curriculum import Rollouts, measure
    from molrl.model_cache import checkpoint_directory
    from molrl.needle_diversity import Policy
    from molrl.string_curriculum_train import fingerprint
    from run_kras_docking_followup import DockingEngine, write

    started = perf_counter()
    source = protocol['source']
    adapter = Path(source['adapter']['path'])
    folder = Path('/ppo-checkpoints') / RUNS / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / 'protocol.json', protocol)
    CHECKPOINTS.commit()
    if digest(adapter / 'adapter_model.safetensors') != source['adapter']['sha256']:
        raise RuntimeError('Warm-start adapter does not match the archived checksum')
    model_path = checkpoint_directory(source['model'], source['revision'])
    if not (model_path / '.molrl-ready').is_file():
        raise RuntimeError('Pinned Qwen snapshot is missing from the Modal cache')

    verifier = DockingEngine()
    verifier.initialize()
    reference = verifier.reference()
    if abs(reference['score'] - (-11.916)) > 0.05:
        raise RuntimeError(f'MRTX1133 Fast score differs from the archived baseline: {reference["score"]}')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={'': 'cuda'}, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.eval()
    initial = fingerprint(get_peft_model_state_dict(model))
    if initial != source['adapter']['fingerprint']:
        raise RuntimeError('Unexpected warm-start adapter state')

    policy = Policy(model, tokenizer, protocol)
    rollouts = Rollouts(policy, verifier, reference, protocol['prompt'])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=protocol['learning_rate'], weight_decay=0.0)
    summary = dict(reference=reference, initial_fingerprint=initial, evaluation={}, updates=[])

    def record(name, chains, data):
        write(folder / f'{name}.json', {'data': data, 'rollouts': chains})
        write(folder / 'summary.json', summary)
        CHECKPOINTS.commit()
        print(json.dumps({'event': name, **data}, allow_nan=False), flush=True)

    def evaluate(name):
        chains, timing = rollouts.collect(protocol['episodes'], protocol['queries'], protocol['evaluation_seed'], -10)
        data = {**timing, 'cutoffs': {str(c): measure(chains, c) for c in protocol['evaluation_cutoffs']}}
        summary['evaluation'][name] = data
        record(name, chains, data)

    evaluate('warm-start')
    for index, cutoff in enumerate(protocol['training_cutoffs'], 1):
        chains, timing = rollouts.collect(protocol['episodes'], protocol['queries'],
                                          protocol['training_seed'] + 10000 * index, cutoff,
                                          protocol['diversity_weight'])
        update_started = perf_counter()
        update = policy.update([SimpleNamespace(rows=chain) for chain in chains], optimizer)
        data = {'cutoff': cutoff, **timing, **measure(chains, cutoff), **update,
                'update_seconds': perf_counter() - update_started,
                'peak_torch_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        summary['updates'].append(data)
        record(f'update-{index:02}', chains, data)

    final = fingerprint(get_peft_model_state_dict(model))
    if final == initial:
        raise RuntimeError('Pilot produced no adapter change')
    model.save_pretrained(folder / 'adapter', safe_serialization=True)
    summary['final_fingerprint'] = final
    summary['adapter_sha256'] = digest(folder / 'adapter/adapter_model.safetensors')
    CHECKPOINTS.commit()
    evaluate('trained')
    summary['elapsed_seconds'] = perf_counter() - started
    write(folder / 'summary.json', summary)
    CHECKPOINTS.commit()
    return summary


@app.local_entrypoint()
def main(run_id: str, arm: str = 'diversity'):
    from molrl.modal_resource_guard import register, require_capacity

    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,49}', run_id):
        raise ValueError('Supply a fresh run id with lowercase letters, digits, underscores or hyphens')
    cli = ROOT / '.venv/bin/modal'
    require_capacity(ROOT, json.loads(subprocess.check_output([cli, 'app', 'list', '--json'])))
    protocol = plan(arm)
    local = ROOT / 'results' / RUNS / run_id
    local.mkdir(parents=True, exist_ok=False)
    (local / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    call = train.spawn(protocol, run_id)
    register(ROOT, app.app_id, call.object_id, 'kras-curriculum-pilot')
    print(f'Call {call.object_id}. Outputs in molrl-ppo-checkpoints/{RUNS}/{run_id}', flush=True)
    result = call.get()
    (local / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    print(json.dumps(plan(), indent=2))
