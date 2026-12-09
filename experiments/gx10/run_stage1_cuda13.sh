#!/usr/bin/env bash
set -euo pipefail

inputs=/home/jrast/gx10-qwen4b-benchmark-20261124
output=${GX10_OUTPUT_DIR:?Submit through gx10-job}
cd "$output"
mkdir -p .cache
export PYTHONPATH="$inputs/src"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$output/.cache"
export HF_HOME="$output/.cache/huggingface"
export HF_HUB_OFFLINE=1

runtime=/srv/gx10-results/b64539f0aa494881b2d81cdcb9c32a66
python="$runtime/cuda13/bin/python"
test -x "$python"
test -r "$runtime/cuda13_ppo.json"
"$python" -m pip freeze > "$output/runtime-requirements.txt"
test -r "$inputs/model/model.safetensors.index.json"
test -r "$inputs/inputs/warmup.json"
test -r "$inputs/inputs/downstream.json"

exec "$python" -u - "$inputs" "$output" <<'PY'
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import monotonic

import torch
from molrl.string_curriculum_train import run
from molrl.task_aware_curriculum import TaskAwareAPI

inputs, output = map(Path, sys.argv[1:])
started = monotonic()
deadline = (datetime.now(timezone.utc) + timedelta(days=3)).isoformat()
warmup = json.loads((inputs / "inputs/warmup.json").read_text())
downstream = json.loads((inputs / "inputs/downstream.json").read_text())
assert warmup["model"] == downstream["model"] == "Qwen/Qwen3-4B-Instruct-2507"
assert warmup["revision"] == downstream["revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554"
assert torch.cuda.is_available(), "The GX10 queue worker cannot see CUDA"
print(f"Stage 1: {torch.cuda.get_device_name()} / PyTorch {torch.__version__}", flush=True)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def train(name, protocol, expected_updates, api=None):
    destination = output / name
    destination.mkdir(exist_ok=True)
    write_json(destination / "protocol.json", protocol)
    counts = Counter()
    print(f"Starting {name}: {expected_updates} updates", flush=True)

    def publish(event):
        counts[event["kind"]] += 1
        with (destination / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")

    result = run(protocol, inputs / "model", destination, publish, task_api=api)
    measured = sum(phase["updates"] for phase in result["phases"].values())
    if result["status"] != "complete" or measured != expected_updates or counts["update"] != expected_updates:
        raise RuntimeError(f"{name} incomplete: {result['status']}, {measured}/{expected_updates} updates")
    return result


warmup_phase, = [phase for phase in warmup["phases"] if phase["name"] == "direct_smiles"]
warmup.update(
    run_name="gx10-instruct-seed-a-smiles",
    deadline_utc=deadline,
    baseline_evaluations=[],
    phases=[dict(warmup_phase, checkpoints=[8], evaluation_plan={})],
)
warmup_result = train("warmup", warmup, 8)
adapter = output / "warmup/adapters/direct_smiles/update-08"
adapter_hash = sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
staged, = [phase for phase in downstream["phases"] if phase["name"] == "staged"]
downstream.update(
    run_name="gx10-instruct-seed-a-curriculum",
    deadline_utc=deadline,
    phases=[dict(staged, adapter_path=str(adapter), adapter_file_sha256=adapter_hash)],
)
downstream["source_smiles"].update(
    remote_directory=str(adapter),
    sha256=adapter_hash,
    adapter_fingerprint=warmup_result["phases"]["direct_smiles"]["final_hash"],
)
api = TaskAwareAPI(downstream)
downstream_result = train("downstream", downstream, 18, api)

evaluation = {}
for condition in ("pretrained", "smiles_initial", "staged18"):
    evaluation[condition] = {}
    for split in ("development", "held_out_evaluation"):
        episodes = []
        for task in downstream["tasks"]:
            if task["split"] == split:
                name = f"{condition}__{task['id']}"
                file = output / "downstream/evaluation" / name / "empty.json"
                episodes.extend(json.loads(file.read_text()))
        assert len(episodes) == 12 and all(len(episode["rows"]) == 20 for episode in episodes)
        evaluation[condition][split] = {
            "episodes": len(episodes),
            "attempts": sum(len(episode["rows"]) for episode in episodes),
            "mean_distinct_qualifying_molecules_at_20": mean(episode[api.metric_key] for episode in episodes),
        }

summary = dict(
    status="complete", model=downstream["model"], revision=downstream["revision"],
    gpu=torch.cuda.get_device_name(), torch=torch.__version__, seed="A",
    updates=26, training_attempts=3520, evaluation=evaluation,
    wall_seconds=monotonic() - started,
)
write_json(output / "summary.json", summary)
print(json.dumps(summary, indent=2), flush=True)
PY
