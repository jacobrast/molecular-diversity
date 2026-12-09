# Live reruns

## RDKit coverage

Use a CUDA host, Python 3.11, and a compatible NVIDIA driver. The original jobs used PyTorch 2.8.0 with CUDA 12.8, Transformers 4.57.6, PEFT 0.17.1, Accelerate 1.10.1, RDKit 2026.3.3, and PyYAML 6.0.3. Use a fresh virtual environment and the public pinned model snapshot.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[transformers]' PyYAML==6.0.3 huggingface-hub==0.36.0
hf download Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --local-dir runs/models/qwen-instruct
```

Reassess the frozen endpoints. The two seed groups both use the shared SMILES warm-up checkpoint.

```sh
for seed in A B; do
  python scripts/run_rdkit.py assess --seed "$seed" \
    --model-dir runs/models/qwen-instruct --run-dir runs/rdkit
done
```

Each assessment writes the resolved protocol and individual rollout records under `runs/rdkit/seed-*/assessment-archived/`. Add `--print-protocol` to resolve inputs and verify the snapshot adapters' digests without loading the model. For a fresh training run, run the shared warm-up once, train the three branches for both seeds, and assess their new endpoints.

```sh
python scripts/run_rdkit.py warmup \
  --model-dir runs/models/qwen-instruct --run-dir runs/rdkit
for seed in A B; do
  for policy in task_only direct staged; do
    python scripts/run_rdkit.py train --fresh --seed "$seed" --policy "$policy" \
      --model-dir runs/models/qwen-instruct --run-dir runs/rdkit
  done
  python scripts/run_rdkit.py assess --fresh --seed "$seed" \
    --model-dir runs/models/qwen-instruct --run-dir runs/rdkit
done
```

The wrapper preserves the training seeds, reward schedules, and frozen trainers, replacing the historical deadline and volume paths with local settings. GPU and library differences can change sampling. `--hours` controls the per-command time budget. Use a new output path for another run. The root-level Modal launchers preserve the original cloud orchestration and its deadlines.

## KRAS docking PPO and Petra

`gx10/run_kras_docking_controls.sh` records the three matched docking training recipes. The training and evaluation gates have distinct roles. The final matched evaluation in `gx10/run_kras_matched_1024.sh` generates 16 searches of 64 proposals and nominates up to two scaffold-distinct candidates per search with Uni-Dock at or below −9.0. Boltz-2 scores those nominees. `gx10/run_kras_cascade.sh` records the Petra branch and its training rewards, including the squared Boltz-2 score and scaffold term. The report's Petra checkpoint is update 4 of the long continuation, from GX10 job `a317561709e64630bfe53755e2673f49`. Its matched evaluation is `c553d8ae15e24a91a5e5c63d98021ef9`.

These files retain the original scheduler configuration. A full rerun requires the GX10 Linux/CUDA workspace, its prepared two-gate input directory and checksums including the original `docking_core.py`, the receptor and ligand-preparation inputs, the Uni-Dock executable, the calibrated Boltz-2 runtime and cache, and the corresponding adapters or upstream training artifacts. The Petra and matched docking arm weights from those GX10 jobs were unavailable in the local archive used for this repository. The public Qwen snapshot is the same Instruct revision used above. The [ranked score archive](../report/data/kras-ranked-scores.json) records the saved run and checkpoint provenance. The earlier Modal docking implementation and the Qwen adapter from the archived Astra Low comparison are included.

## Astra comparisons

The original Astra Low run uses the archived Qwen docking adapter shipped under `results/kras_full_curriculum/kras-unidock-a100-recovery-v1/`. A live run requires a Codex CLI session with access to the recorded hosted model ID and effort settings, a Modal account, and GPU quota. Install `requirements-cloud.txt` in a Python 3.11 environment at the repository root. The archived hosted model ID and effort are recorded in the runner's `protocol.json`. Endpoint availability and hosted generations depend on the service.

Create the Modal volumes `molrl-qwen-model-cache` and `molrl-ppo-checkpoints` if they do not already exist in the replication workspace. Stage the pinned Instruct snapshot and the included adapter. Verify existing assets before reusing or replacing them.

```sh
printf '%s\n' 'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554' \
  > runs/models/qwen-instruct/.molrl-ready
.venv/bin/modal volume put molrl-qwen-model-cache runs/models/qwen-instruct \
  /Qwen--Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554
.venv/bin/modal volume put molrl-ppo-checkpoints \
  results/kras_full_curriculum/kras-unidock-a100-recovery-v1/remote/seed-A/diversity/adapter \
  /kras_full_curriculum/kras-unidock-a100-recovery-v1/seed-A/diversity/adapter
```

These commands make hosted model requests and start workers. Use new run IDs.

```sh
cd results/kras_qwen_astra_head_to_head_prepared
export PYTHONPATH="../..:../../src"
../../.venv/bin/modal run --detach head_to_head.py::run --run-id qwen-astra-replay
../../.venv/bin/python astra_effort_pilot.py --run-id astra-effort-pilot-replay --execute
../../.venv/bin/modal run --detach astra_effort_sweep.py::continue_efforts \
  --run-id astra-effort-replay --pilot-id astra-effort-pilot-replay
```

The High/Ultra runner uses the archived Low protocol and the calibration metadata retained at its original path. The first round of the follow-up comes from the new High/Ultra pilot. Offline verification uses the original High/Ultra nomination manifest and all 66 affinity receipts, including the two recovered batches.

## Instruct and Thinking

The [GX10 scripts](gx10/) preserve the 26-update checkpoint comparison and the full 65-update Thinking run. The Thinking base is `Qwen/Qwen3-4B-Thinking-2507` at revision `768f209d9ea81521153ed38c47d515654e938aea`. The Thinking runner requires the original `cot-inputs/protocol.json`, its prepared GX10 workspace, and the CUDA 13.0 validation receipt. The original staged Thinking protocol and validation receipt were unavailable in the local archive. The Instruct and Thinking timing receipts cover 26 and 65 updates respectively. Both include evaluation.
