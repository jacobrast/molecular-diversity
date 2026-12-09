#!/usr/bin/env bash
set -euo pipefail

base=/home/jrast/gx10-qwen4b-benchmark-20261124
inputs=/srv/gx10-workspace/qwen-kras-two-gate-20261124
calibrated=/srv/gx10-results/4456b43b76404258ab34d962cb3ddd3c
runtime=/srv/gx10-results/58141480f2d14499b1c8e56c2699cfac
output=${GX10_OUTPUT_DIR:?Submit through gx10-job}
cd "$output"

export PATH="$runtime/tools/bin:$calibrated/.venv/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$inputs:$base/cot-src"
export XDG_CACHE_HOME="$output/.cache" HF_HOME="$output/.cache/huggingface"
export TMPDIR="$output/.cache" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$TMPDIR"
(cd "$inputs" && sha256sum -c SHA256SUMS)

"$calibrated/.venv/bin/python" -u - "$base" "$inputs" "$output" <<'PY'
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from docking_core import DockingBatcher, DockingPPO
from gated_ppo import read, write
from molrl.string_curriculum_train import run
from run_kras_docking_followup import DockingEngine

UPDATES = 18
CUTOFF = -7.5
WARMUP_SHA256 = '2b75aeb29da42c05c20d09aced207c9b25ea5e855dd402c4a0d24e8a63955e5e'
WARMUP_FINGERPRINT = 'c7a04018eb3cdb238fe5f6e6c826584b0dedb35106f135152551ee6e7c26fab4'
STAGED_SEED = 8081100


class DockingControls(DockingPPO):
    def validate_training_stage(self, stage):
        super().validate_training_stage('qualification' if stage == 'task_only' else stage)

    def score_batch(self, responses, histories, stage):
        rows = super().score_batch(responses, histories, 'qualification')
        if stage == 'task_only':
            for row in rows:
                row['reward'] = float(row['hit'])
        return rows


def main():
    base, inputs, output = map(Path, sys.argv[1:])
    original = read(base / 'inputs/downstream.json')
    init = base / 'inputs/smiles-08'
    if sha256((init / 'adapter_model.safetensors').read_bytes()).hexdigest() != WARMUP_SHA256:
        raise ValueError('The warmup must be the saved checkpoint used by the staged-novelty arm')
    if not torch.cuda.is_available() or torch.version.cuda != '13.0':
        raise RuntimeError('The validated CUDA 13 runtime is unavailable')
    torch.set_num_threads(2)
    engine = DockingEngine()
    engine.initialize()
    reference = engine.reference()
    write(output / 'unidock-reference.json', reference)
    if reference['score'] > -9.0:
        raise ValueError('The Uni-Dock reference failed the benchmark gate')
    api = DockingControls(DockingBatcher(engine, reference['connectivity']),
                          read(inputs / 'verifier.json')['prompt'], CUTOFF)
    protocol = dict(
        model=original['model'], revision=original['revision'], seed=STAGED_SEED,
        initialization_seed=original['initialization_seed'], evaluation_seed=23112026,
        deadline_utc=(datetime.now(timezone.utc) + timedelta(hours=16)).isoformat(),
        settings=dict(original['settings'], rollout_progress_interval=5, replay_logit_chunk_size=32),
        baseline_evaluations=[], docking_cutoff=CUTOFF,
        phases=[
            dict(name=name, stage='qualification', reset=True, updates=UPDATES,
                 checkpoints=[6, 12, 18], adapter_path=str(init), adapter_file_sha256=WARMUP_SHA256,
                 training_stages=[stage], evaluation_plan={})
            for name, stage in (('task_only', 'task_only'), ('direct_novelty', 'qualification'))
        ],
    )
    job = output / 'ppo'
    job.mkdir()
    write(job / 'protocol.json', protocol)
    updates = []

    def publish(event):
        if event['kind'] != 'update':
            return
        row = event['row']
        update = {name: row[name] for name in ('phase', 'update', 'stage', 'optimizer_steps', 'seconds',
                                               'rollout_seconds', 'mean_episode_reward', 'validity')}
        updates.append(update)
        write(output / 'progress.json', updates)
        print('DOCKING CONTROL UPDATE ' + json.dumps(update, allow_nan=False), flush=True)

    print('DOCKING CONTROLS ' + json.dumps(dict(seed=STAGED_SEED, cutoff=CUTOFF, warmup=WARMUP_SHA256,
          reference=reference['score'], gpu=torch.cuda.get_device_name())), flush=True)
    summary = run(protocol, base / 'model', job, publish, task_api=api)
    if summary['status'] != 'complete' or len(updates) != 2 * UPDATES:
        raise RuntimeError('The matched control training did not complete all 36 scheduled updates')
    for name in ('task_only', 'direct_novelty'):
        row = summary['phases'][name]
        if row['updates'] != UPDATES or row['phase_initial_hash'] != WARMUP_FINGERPRINT:
            raise RuntimeError(f'The saved {name} branch does not match the staged curriculum warmup')
    write(output / 'summary.json', dict(status='complete', phases=summary['phases'], updates=updates,
                                        elapsed_seconds=summary['elapsed_seconds'], cutoff=CUTOFF))
    print(f'DOCKING CONTROLS COMPLETE: two 18-update branches in {summary["elapsed_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
PY
