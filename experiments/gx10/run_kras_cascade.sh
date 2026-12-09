#!/usr/bin/env bash
set -euo pipefail

mode=warmup
runtime_id=58141480f2d14499b1c8e56c2699cfac
warmup_id=
paired_id=
replication_id=
reward_comparison_id=
best_reward_id=
reward_validation_id=
extension_id=
scaffold_comparison_id=
continuation_start=unidock_only
base=/home/jrast/gx10-qwen4b-benchmark-20261124
inputs=/srv/gx10-workspace/qwen-kras-two-gate-20261124
calibrated=/srv/gx10-results/4456b43b76404258ab34d962cb3ddd3c
runtime="/srv/gx10-results/$runtime_id"
output=${GX10_OUTPUT_DIR:?Submit through gx10-job}
cd "$output"

export PATH="$runtime/tools/bin:$calibrated/.venv/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$inputs:$base/cot-src"
export XDG_CACHE_HOME="$output/.cache" HF_HOME="$output/.cache/huggingface"
export TMPDIR="$output/.cache" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$TMPDIR"

test -s "$runtime/runtime.json"
test -x "$runtime/tools/bin/unidock"
(cd "$inputs" && sha256sum -c SHA256SUMS)
cp -a --reflink=auto "$calibrated/boltz-model-cache" "$output/"
scores="$calibrated/boltz-scores.json"
if [[ "$mode" == paired ]]; then
    scores="/srv/gx10-results/$warmup_id/boltz-scores.json"
elif [[ "$mode" == audit || "$mode" == replicate ]]; then
    scores="/srv/gx10-results/$paired_id/boltz-scores.json"
elif [[ "$mode" == compare_reward ]]; then
    scores="/srv/gx10-results/$replication_id/boltz-scores.json"
elif [[ "$mode" == compare_best ]]; then
    scores="/srv/gx10-results/$reward_comparison_id/boltz-scores.json"
elif [[ "$mode" == validate_rewards ]]; then
    scores="/srv/gx10-results/$best_reward_id/boltz-scores.json"
elif [[ "$mode" == extend_reward ]]; then
    scores="/srv/gx10-results/$reward_validation_id/boltz-scores.json"
elif [[ "$mode" == compare_scaffolds ]]; then
    scores="/srv/gx10-results/$extension_id/boltz-scores.json"
elif [[ "$mode" == continue_best || "$mode" == task_only ]]; then
    scores="/srv/gx10-results/$scaffold_comparison_id/boltz-scores.json"
fi
cp "$scores" "$output/boltz-scores.json"

cat > "$output/cascade.py" <<'PY'
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

import torch

from docking_core import DockingBatcher, DockingPPO
from gated_ppo import BINDER_CUTOFF, DOCKING_CUTOFF, BoltzVerifier, read, write
from run_kras_docking_followup import DockingEngine

WARMUP_UPDATES = 4
MATCHED_UPDATES = 6
CONTINUATION_UPDATES = 5
EXTENSION_UPDATES = 3
SCAFFOLD_UPDATES = 4
LONG_CONTINUATION_UPDATES = 8
SCAFFOLD_THRESHOLD = 0.40
SCAFFOLD_BONUS = 0.30
EVAL_SEED = 530703
BOLTZ_BATCH = 24
CASCADE_STAGES = ('cascade', 'tail_cascade', 'best_cascade', 'scaffold_tail')
DEADLINE = datetime.fromisoformat('2026-11-29T22:03:00+00:00')
PREVIOUS_PEAK = 0.625228762626648


def make_runner(source, output, finalize):
    # Score a complete rollout at once. Prompts still depend on the original
    # per-attempt Uni-Dock feedback. Only the PPO reward depends on Boltz-2.
    trainer = source.read_text()
    anchor = '        episodes=[dict(stage=stage,episode=i,rows=r,**summarize_episode(r,initials[i]))'
    if trainer.count(anchor) != 1:
        raise RuntimeError('Cannot locate the rollout-completion hook in the staged trainer')
    copy = output / 'cascade_trainer.py'
    copy.write_text(trainer.replace(anchor, '        finalize_rollout(stage, rows)\n' + anchor, 1))
    spec = spec_from_file_location('cascade_trainer', copy)
    module = module_from_spec(spec)
    module.finalize_rollout = finalize
    spec.loader.exec_module(module)
    return module.run


def metrics(episodes):
    candidates = {}
    scaffolds = set()
    episode_scores = []
    for episode in episodes:
        scores = []
        for row in episode['rows']:
            score = row.get('boltz2_score')
            if score is not None:
                scores.append(score)
                candidates[row['canonical']] = score
                if row.get('scaffold'):
                    scaffolds.add(row['scaffold'])
        episode_scores.append(scores)
    unique = list(candidates.values())
    episode_best = [max(scores, default=0.0) for scores in episode_scores]
    return dict(
        episodes=len(episodes),
        attempts=sum(len(episode['rows']) for episode in episodes),
        mean_gated_score_per_episode=mean(sum(scores) for scores in episode_scores),
        unique_docking_passes_scored=len(unique),
        unique_docking_pass_scaffolds=len(scaffolds),
        mean_boltz_among_unique_passes=mean(unique) if unique else None,
        median_boltz_among_unique_passes=median(unique) if unique else None,
        max_boltz=max(unique, default=None),
        mean_episode_best_boltz=mean(episode_best),
        unique_boltz_at_least_050=sum(score >= BINDER_CUTOFF for score in unique),
        unique_boltz_at_least_060=sum(score >= 0.60 for score in unique),
        unique_boltz_at_least_065=sum(score >= 0.65 for score in unique),
        scaffolds_at_least_050=len({row['scaffold'] for episode in episodes for row in episode['rows']
                                   if row.get('joint_pass') and row.get('scaffold')}),
        episodes_with_boltz_at_least_050=sum(any(score >= BINDER_CUTOFF for score in scores)
                                             for scores in episode_scores),
        episode_gated_scores=[sum(scores) for scores in episode_scores],
        episode_best_boltz=episode_best,
    )


class CascadePPO(DockingPPO):
    metric_key = 'unique_hits'

    def __init__(self, batcher, verifier, eval_episodes):
        super().__init__(batcher, verifier.config['prompt'], DOCKING_CUTOFF)
        self.verifier = verifier
        self.eval_episodes = eval_episodes

    def validate_training_stage(self, stage):
        if stage not in CASCADE_STAGES:
            super().validate_training_stage(stage)

    def evaluation_spec(self, stage):
        return dict(episodes_per_history_condition=self.eval_episodes, history_conditions=['empty'], prefilled_size=0)

    def score_batch(self, responses, histories, stage):
        dock_stage = 'qualification' if stage in (*CASCADE_STAGES, 'assessment') else stage
        return super().score_batch(responses, histories, dock_stage)

    def finalize(self, stage, episodes):
        if stage not in (*CASCADE_STAGES, 'assessment'):
            return
        rows = [row for episode in episodes for row in episode]
        keys = list(dict.fromkeys(row['canonical'] for row in rows if row['hit'] and not row['repeat']))
        missing = sum(key not in self.verifier.scores for key in keys)
        print(f'CASCADE {stage}: {len(keys)} unique docking passes; {missing} new Boltz-2 calls', flush=True)
        if missing:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        scores = {}
        for start in range(0, len(keys), BOLTZ_BATCH):
            scores.update(self.verifier.score(keys[start:start + BOLTZ_BATCH]))
        for row in rows:
            eligible = row['hit'] and not row['repeat']
            score = scores[row['canonical']] if eligible else None
            row['boltz2_score'] = score
            row['joint_pass'] = score is not None and score >= BINDER_CUTOFF
            if stage in CASCADE_STAGES:
                row['reward'] = score if score is not None else 0.0
        if stage in ('tail_cascade', 'scaffold_tail'):
            # Keep total rollout reward constant so the comparison changes the
            # relative reward for high scores without a global scale change.
            reward_sum = sum(row['reward'] for row in rows)
            scaffold_counts = Counter(row['scaffold'] for row in rows
                                      if row['reward'] >= SCAFFOLD_THRESHOLD and row.get('scaffold'))
            for row in rows:
                weight = 1.0
                if stage == 'scaffold_tail' and row['reward'] >= SCAFFOLD_THRESHOLD and row.get('scaffold'):
                    weight += SCAFFOLD_BONUS / sqrt(scaffold_counts[row['scaffold']])
                row['reward'] = weight * row['reward'] ** 2
            shaped_sum = sum(row['reward'] for row in rows)
            if shaped_sum:
                for row in rows:
                    row['reward'] *= reward_sum / shaped_sum
        elif stage == 'best_cascade':
            raw_total = sum(row['reward'] for row in rows)
            best_total = 0.0
            for episode in episodes:
                best = 0.0
                for row in episode:
                    score = row['reward']
                    row['reward'] = max(0.0, score - best)
                    best = max(best, score)
                best_total += best
            if best_total:
                # The increments telescope to each episode's best score.
                # Use a common batch scale to match the raw reward magnitude.
                for row in rows:
                    row['reward'] *= raw_total / best_total

    def episode_summary(self, rows, initial):
        result = super().episode_summary(rows, initial)
        return dict(result, full_twenty=result['unique_hits'] == len(rows))


def phase(name, stage, updates, adapter, evaluations):
    # The trainer loads each phase adapter before its update-zero evaluation.
    result = dict(name=name, stage=stage, reset=True, updates=updates,
                  checkpoints=sorted(set([updates, 2, 4]) & set(range(1, updates + 1))),
                  adapter_path=str(adapter), evaluation_plan=evaluations)
    if '{run_root}' not in str(adapter):
        result['adapter_file_sha256'] = sha256((adapter / 'adapter_model.safetensors').read_bytes()).hexdigest()
    return result


def evaluation(name):
    return [dict(name=name, stage='assessment')]


def publish(event, job, verifier, updates, evaluations, eval_episodes):
    kind = event['kind']
    if kind == 'update':
        update = event['row']
        record = {key: update[key] for key in ('phase', 'stage', 'update', 'optimizer_steps', 'seconds',
                                              'rollout_seconds', 'mean_episode_reward', 'validity',
                                              'approximate_kl')}
        record['unique_docking_passes'] = len({
            row['canonical'] for episode in update['episodes'] for row in episode['rows']
            if row['hit'] and not row['repeat']
        })
        if update['stage'] in CASCADE_STAGES:
            record['boltz'] = metrics(update['episodes'])
        updates.append(record)
        print('CASCADE UPDATE ' + json.dumps(record, allow_nan=False), flush=True)
    elif kind == 'evaluation_commit':
        name = event['condition']
        episodes = read(job / 'evaluation' / name / 'empty.json')
        if len(episodes) != eval_episodes or any(len(episode['rows']) != 20 for episode in episodes):
            raise RuntimeError(f'Incomplete evaluation {name}')
        evaluations[name] = metrics(episodes)
        print(f'CASCADE EVAL {name} ' + json.dumps(evaluations[name], allow_nan=False), flush=True)
    write(job.parent / 'progress.json', dict(updates=updates, evaluations=evaluations,
                                             new_boltz_complexes=verifier.new_calls))


def audit_gate(verifier, output, warmup, pair):
    known = {}
    for root, names in ((warmup, ('archived', 'after_warmup')), (pair, ('unidock_only', 'cascade'))):
        for name in names:
            episodes = read(root / 'ppo/evaluation' / name / 'empty.json')
            for episode in episodes:
                for row in episode['rows']:
                    if row['score'] is not None:
                        known.setdefault(row['canonical'], row['score'])
    rng = Random(553703)
    results = []
    for lo, hi in ((-9.0, -8.75), (-8.75, -8.5)):
        pool = sorted(key for key, docking_score in known.items() if lo < docking_score <= hi)
        selected = rng.sample(pool, min(24, len(pool)))
        scores = verifier.score(selected)
        values = list(scores.values())
        record = dict(lower_docking_exclusive=lo, upper_docking_inclusive=hi,
                      available=len(pool), selected=len(selected), median_boltz=median(values) if values else None,
                      max_boltz=max(values, default=None), boltz_at_least_050=sum(v >= BINDER_CUTOFF for v in values),
                      candidates=[dict(canonical=key, docking=known[key], boltz=scores[key]) for key in selected])
        results.append(record)
        print('CASCADE GATE AUDIT ' + json.dumps({k: v for k, v in record.items() if k != 'candidates'}), flush=True)
        write(output / 'summary.json', dict(bands=results, new_boltz_complexes=verifier.new_calls))


def extension_phase(validation, branches, output):
    evaluations = read(validation / 'summary.json')['evaluations']
    names = ('raw_reward', 'tail_reward')
    def ranking(name):
        row = evaluations[name]
        return (row['unique_boltz_at_least_050'], row['mean_episode_best_boltz'], row['max_boltz'] or 0.0)
    winner = max(names, key=ranking)
    receipt = dict(checkpoint=winner, ranking={name: ranking(name) for name in names})
    write(output / 'selection.json', receipt)
    print('CASCADE EXTENSION START ' + json.dumps(receipt), flush=True)
    stage = 'cascade' if winner == 'raw_reward' else 'tail_cascade'
    adapter = branches / 'ppo/adapters' / winner / 'update-05'
    return phase('extended', stage, EXTENSION_UPDATES, adapter, {
        '0': evaluation('extension_start'), str(EXTENSION_UPDATES): evaluation('extended'),
    })


def confirm_peaks(inputs, output, job, evaluation_results, names, deadline):
    if max((evaluation_results[name]['max_boltz'] or 0.0) for name in names) <= PREVIOUS_PEAK:
        return
    peaks = {}
    for name in names:
        episodes = read(job / 'evaluation' / name / 'empty.json')
        rows = [row for episode in episodes for row in episode['rows'] if row.get('boltz2_score') is not None]
        if rows:
            best = max(rows, key=lambda row: row['boltz2_score'])
            peaks[name] = (best['canonical'], best['boltz2_score'])
    report = dict(frozen_scores={name: score for name, (_, score) in peaks.items()}, seeds={})
    for seed in (330703, 340703):
        if datetime.now(timezone.utc) + timedelta(minutes=10) >= deadline:
            break
        directory = output / f'boltz-seed-{seed}'
        directory.mkdir()
        (directory / 'boltz-model-cache').symlink_to(output / 'boltz-model-cache', target_is_directory=True)
        verifier = BoltzVerifier(inputs, directory)
        args = verifier.config['cli_args']
        if '--seed' in args:
            args[args.index('--seed') + 1] = str(seed)
        else:
            verifier.config['cli_args'] = [arg for arg in args if not arg.startswith('--seed=')] + ['--seed', str(seed)]
        control = verifier.config['control']
        scores = verifier.score([control, *(key for key, _ in peaks.values())])
        if scores[control] < BINDER_CUTOFF:
            raise RuntimeError(f'Boltz-2 control failed on extension confirmation seed {seed}')
        report['seeds'][str(seed)] = {name: scores[key] for name, (key, _) in peaks.items()}
        write(output / 'peak-confirmation.json', report)
    print('CASCADE EXTENSION PEAK ' + json.dumps(report), flush=True)


def scaffold_phases(extension, branches, output):
    summary = read(extension / 'summary.json')
    evaluation_results = summary['evaluations']
    selection = read(extension / 'selection.json')['checkpoint']
    start, end = (evaluation_results[name] for name in ('extension_start', 'extended'))
    # Carry forward the extension only if it raised the typical episode peak
    # without lowering the number of high-scoring unique candidates.
    use_extension = (end['mean_episode_best_boltz'] > start['mean_episode_best_boltz']
                     and end['unique_boltz_at_least_050'] >= start['unique_boltz_at_least_050'])
    adapter = (extension / 'ppo/adapters/extended/update-03' if use_extension
               else branches / 'ppo/adapters' / selection / 'update-05')
    receipt = dict(used_extension=use_extension, source_reward=selection, adapter=str(adapter),
                   scaffold_minimum_boltz=SCAFFOLD_THRESHOLD, max_relative_scaffold_bonus=SCAFFOLD_BONUS)
    write(output / 'selection.json', receipt)
    print('CASCADE SCAFFOLD START ' + json.dumps(receipt), flush=True)
    last = str(SCAFFOLD_UPDATES)
    return [phase('squared_control', 'tail_cascade', SCAFFOLD_UPDATES, adapter,
                  {'0': evaluation('scaffold_start'), last: evaluation('squared_control')}),
            phase('scaffold_bonus', 'scaffold_tail', SCAFFOLD_UPDATES, adapter,
                  {last: evaluation('scaffold_bonus')})]


def long_continuation(scaffold_comparison, output):
    evaluations = read(scaffold_comparison / 'summary.json')['evaluations']
    confirmation = scaffold_comparison / 'peak-confirmation.json'
    seeds = list(read(confirmation)['seeds'].values()) if confirmation.exists() else []
    names = ('squared_control', 'scaffold_bonus')
    def ranking(name):
        row = evaluations[name]
        peak = mean(seed[name] for seed in seeds) if seeds else row['max_boltz'] or 0.0
        return (round(peak, 2), row['unique_boltz_at_least_050'], row['mean_episode_best_boltz'])
    winner = max(names, key=ranking)
    receipt = dict(checkpoint=winner, ranking={name: ranking(name) for name in names},
                   peak_confirmation_seeds=len(seeds))
    write(output / 'selection.json', receipt)
    print('CASCADE CONTINUATION START ' + json.dumps(receipt), flush=True)
    adapter = scaffold_comparison / 'ppo/adapters' / winner / 'update-04'
    stage = 'scaffold_tail' if winner == 'scaffold_bonus' else 'tail_cascade'
    return phase('long_continuation', stage, LONG_CONTINUATION_UPDATES, adapter, {
        '0': evaluation('continuation_start'), '4': evaluation('continuation_04'),
        str(LONG_CONTINUATION_UPDATES): evaluation('continuation_08'),
    })


def main():
    mode = sys.argv[1]
    inputs, base, output = map(Path, sys.argv[2:5])
    source = base / 'cot-src/molrl/string_curriculum_train.py'
    archived = inputs / 'adapter'
    verifier = BoltzVerifier(inputs, output)
    control_score = verifier.scores[verifier.config['control']]
    if not control_score >= BINDER_CUTOFF:
        raise RuntimeError('Verified Boltz-2 control did not pass')
    if not torch.cuda.is_available() or torch.version.cuda != '13.0':
        raise RuntimeError('The validated CUDA 13 stack is unavailable')
    if mode == 'audit':
        audit_gate(verifier, output, Path(sys.argv[5]), Path(sys.argv[6]))
        return
    engine = DockingEngine()
    engine.initialize()
    reference = engine.reference()
    if reference['score'] > DOCKING_CUTOFF:
        raise RuntimeError('Uni-Dock control did not pass the frozen gate')
    print(f"CASCADE controls: Uni-Dock {reference['score']:.3f}; Boltz-2 {control_score:.6f}", flush=True)

    original = read(base / 'inputs/downstream.json')
    settings = dict(original['settings'], rollout_progress_interval=5, replay_logit_chunk_size=32)
    eval_seed, eval_episodes = EVAL_SEED, 8
    if mode == 'warmup':
        seed = 790703
        phases = [phase('unidock_warmup', 'shaping', WARMUP_UPDATES, archived, {
            '0': evaluation('archived'),
            str(WARMUP_UPDATES): evaluation('after_warmup'),
        })]
    elif mode == 'paired':
        seed = 840703
        warmup = Path(sys.argv[5]) / 'ppo/adapters/unidock_warmup/update-04'
        phases = [
            phase('unidock_only', 'shaping', MATCHED_UPDATES, warmup,
                  {str(MATCHED_UPDATES): evaluation('unidock_only')}),
            phase('cascade', 'cascade', MATCHED_UPDATES, warmup,
                  {str(MATCHED_UPDATES): evaluation('cascade')}),
        ]
    elif mode == 'replicate':
        seed, eval_seed, eval_episodes = 840703, 918703, 16
        warmup = Path(sys.argv[5]) / 'ppo/adapters/unidock_warmup/update-04'
        pair = Path(sys.argv[6]) / 'ppo/adapters'
        comparisons = {'archived': archived, 'after_warmup': warmup,
                       'unidock_only': pair / 'unidock_only/update-06',
                       'cascade': pair / 'cascade/update-06'}
        phases = [phase(name, 'shaping', 0, adapter, {'0': evaluation(name)})
                  for name, adapter in comparisons.items()]
    elif mode == 'compare_reward':
        seed, eval_seed, eval_episodes = 935703, 1010703, 12
        start = sys.argv[7]
        if start not in ('unidock_only', 'cascade'):
            raise ValueError('Expected a completed arm of the initial comparison')
        adapter = Path(sys.argv[6]) / 'ppo/adapters' / start / 'update-06'
        phases = [
            phase('raw_reward', 'cascade', CONTINUATION_UPDATES, adapter,
                  {'0': evaluation('continuation_start'), str(CONTINUATION_UPDATES): evaluation('raw_reward')}),
            phase('tail_reward', 'tail_cascade', CONTINUATION_UPDATES, adapter,
                  {str(CONTINUATION_UPDATES): evaluation('tail_reward')}),
        ]
    elif mode == 'compare_best':
        seed, eval_seed, eval_episodes = 935703, 1010703, 12
        adapter = Path(sys.argv[6]) / 'ppo/adapters/unidock_only/update-06'
        phases = [phase('best_reward', 'best_cascade', CONTINUATION_UPDATES, adapter,
                        {str(CONTINUATION_UPDATES): evaluation('best_reward')})]
    elif mode == 'validate_rewards':
        seed, eval_seed, eval_episodes = 935703, 1037703, 16
        branch = Path(sys.argv[8]) / 'ppo/adapters'
        best = Path(sys.argv[9]) / 'ppo/adapters/best_reward/update-05'
        comparisons = {
            'continuation_start': Path(sys.argv[6]) / 'ppo/adapters/unidock_only/update-06',
            'raw_reward': branch / 'raw_reward/update-05',
            'tail_reward': branch / 'tail_reward/update-05',
            'best_reward': best,
        }
        phases = [phase(name, 'shaping', 0, adapter, {'0': evaluation(name)})
                  for name, adapter in comparisons.items()]
    elif mode == 'extend_reward':
        seed, eval_seed, eval_episodes = 1084703, 1142703, 12
        phases = [extension_phase(Path(sys.argv[10]), Path(sys.argv[8]), output)]
    elif mode == 'compare_scaffolds':
        seed, eval_seed, eval_episodes = 1270703, 1310703, 12
        phases = scaffold_phases(Path(sys.argv[11]), Path(sys.argv[8]), output)
    elif mode == 'continue_best':
        seed, eval_seed, eval_episodes = 1390703, 1442703, 12
        phases = [long_continuation(Path(sys.argv[12]), output)]
    elif mode == 'task_only':
        # Complete the plain squared-reward branch with the same seeds and
        # number of updates as the scaffold-bonus checkpoint in the comparison.
        seed, eval_seed, eval_episodes = 1390703, 1442703, 12
        adapter = Path(sys.argv[12]) / 'ppo/adapters/squared_control/update-04'
        phases = [phase('task_only', 'tail_cascade', 4, adapter, {
            '0': evaluation('task_only_start'), '4': evaluation('task_only_04'),
        })]
    else:
        raise ValueError(f'Unknown experiment mode {mode}')

    deadline = datetime.now(timezone.utc) + timedelta(hours=22)
    if mode in ('compare_best', 'validate_rewards', 'extend_reward'):
        deadline = min(deadline, DEADLINE)
    protocol = dict(
        model=original['model'], revision=original['revision'], seed=seed,
        initialization_seed=original['initialization_seed'], evaluation_seed=eval_seed,
        deadline_utc=deadline.isoformat(),
        settings=settings, phases=phases, baseline_evaluations=[],
    )
    api = CascadePPO(DockingBatcher(engine, reference['connectivity']), verifier, eval_episodes)
    run = make_runner(source, output, api.finalize)
    job = output / 'ppo'
    job.mkdir()
    write(job / 'protocol.json', protocol)
    updates, evaluations = [], {}
    report = partial(publish, job=job, verifier=verifier, updates=updates, evaluations=evaluations,
                     eval_episodes=eval_episodes)
    summary = run(protocol, base / 'model', job, report, task_api=api)
    summary.update(read(output / 'progress.json'), mode=mode, unidock_control=reference['score'],
                   boltz2_control=control_score, evaluation_seed=eval_seed,
                   docking_cutoff=DOCKING_CUTOFF, boltz2_pass_threshold=BINDER_CUTOFF)
    write(output / 'summary.json', summary)
    print('CASCADE SUMMARY ' + json.dumps(summary, allow_nan=False), flush=True)
    if summary['status'] != 'complete' or any(not update['optimizer_steps'] for update in updates):
        raise RuntimeError(f"Curriculum incomplete or signal missing: {summary['status']}")
    if mode == 'extend_reward':
        confirm_peaks(inputs, output, job, evaluations, ('extension_start', 'extended'), deadline)
    elif mode == 'compare_scaffolds':
        confirm_peaks(inputs, output, job, evaluations, ('scaffold_start', 'squared_control', 'scaffold_bonus'), deadline)
    elif mode == 'continue_best':
        confirm_peaks(inputs, output, job, evaluations, ('continuation_start', 'continuation_04', 'continuation_08'),
                      deadline)


if __name__ == '__main__':
    main()
PY

runner=("$calibrated/.venv/bin/python")
if [[ "$mode" == extend_reward ]]; then
    remaining=$(( $(date --date='2026-11-29 22:03:00 UTC' +%s) - $(date +%s) ))
    if ((remaining <= 0)); then
        printf 'The GX10 experiment budget expired before this continuation could start.\n' >&2
        exit 124
    fi
    runner=(timeout --signal=TERM "${remaining}s" "${runner[@]}")
fi
exec "${runner[@]}" -u "$output/cascade.py" "$mode" "$inputs" "$base" "$output" \
    "/srv/gx10-results/$warmup_id" "/srv/gx10-results/$paired_id" "$continuation_start" \
    "/srv/gx10-results/$reward_comparison_id" "/srv/gx10-results/$best_reward_id" \
    "/srv/gx10-results/$reward_validation_id" "/srv/gx10-results/$extension_id" \
    "/srv/gx10-results/$scaffold_comparison_id"
