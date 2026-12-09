"""Run the archived RDKit curriculum protocols on a local Qwen snapshot."""
import argparse
import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = ROOT / "experiments" / "protocols"
WEIGHTS = "adapter_model.safetensors"
ASSESSMENT_NAMES = {"task_only": "task_only18", "direct": "new_direct18", "staged": "new_staged18"}
ARCHIVED_NOVELTY = ROOT / "results/task_aware_curriculum_20261118_v1"
ARCHIVED_CONTROL = ROOT / "results/compact_task_only_20261118_v1"
ARCHIVED_WARMUP = ROOT / "results/sequential_string_curriculum_20261117_v2/adapters/direct_smiles/update-08"


def protocol_for(args):
    run_dir = args.run_dir.resolve()
    source = {
        "warmup": "rdkit-warmup",
        "train": "rdkit-task-only" if args.policy == "task_only" else "rdkit-novelty",
        "assess": "rdkit-assessment",
    }[args.stage]
    protocol = json.loads((PROTOCOLS / f"{source}.json").read_text())
    protocol["deadline_utc"] = (datetime.now(timezone.utc) + timedelta(hours=args.hours)).isoformat()
    if args.stage == "warmup":
        destination = run_dir / "warmup"
        phase = next(item for item in protocol["phases"] if item["name"] == "direct_smiles")
        protocol["phases"] = [phase]
        return protocol, destination

    protocol["seed"] = protocol["training_seeds"][args.seed]
    seed_dir = run_dir / f"seed-{args.seed}"
    if args.stage == "train":
        destination = seed_dir / args.policy
        phase = next(item for item in protocol["phases"] if item["name"] == args.policy)
        protocol["phases"] = [phase]
        if args.fresh:
            adapter = run_dir / "warmup/adapters/direct_smiles/update-08"
            point_at(phase, adapter)
        else:
            point_at(phase, ARCHIVED_WARMUP, phase["adapter_file_sha256"])
    else:
        destination = seed_dir / ("assessment-fresh" if args.fresh else "assessment-archived")
        archived = protocol["source_adapters"][args.seed]
        phases = {phase["name"]: phase for phase in protocol["phases"]}
        warmup = phases["smiles8"]
        protocol["phases"] = [warmup]
        if args.fresh:
            point_at(warmup, run_dir / "warmup/adapters/direct_smiles/update-08")
        else:
            point_at(warmup, ARCHIVED_WARMUP, archived["smiles8"]["sha256"])
        for policy, name in ASSESSMENT_NAMES.items():
            phase = phases[name]
            local = seed_dir / policy
            frozen = (ARCHIVED_CONTROL if policy == "task_only" else ARCHIVED_NOVELTY) / seed_dir.name
            adapter = (local if args.fresh else frozen) / f"adapters/{policy}/update-18"
            point_at(phase, adapter, None if args.fresh else archived[name]["sha256"])
            protocol["phases"].append(phase)
    return protocol, destination


def point_at(phase, path, expected=None):
    file = path / WEIGHTS
    if not file.is_file():
        raise FileNotFoundError(f"Required adapter is missing: {file}")
    digest = sha256(file.read_bytes()).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"Adapter checksum mismatch: {file}")
    phase.update(adapter_path=str(path), adapter_file_sha256=digest)


def frozen_trainer(warmup, protocol):
    name = "rdkit_warmup_train" if warmup else "rdkit_property_train"
    file = ROOT / "experiments" / "frozen" / f"{name}.py"
    expected = protocol["source_sha256"]["src/molrl/string_curriculum_train.py"]
    if sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Trainer checksum mismatch: {file}")
    spec = spec_from_file_location(name, file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("warmup", "train", "assess"))
    parser.add_argument("--model-dir", type=Path, help="Local pinned Qwen snapshot.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", choices=("A", "B"), default="A")
    parser.add_argument("--policy", choices=tuple(ASSESSMENT_NAMES), default="staged")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--fresh", action="store_true", help="Use the checkpoints created in this run directory.")
    parser.add_argument("--print-protocol", action="store_true", help="Validate inputs and show the resolved protocol.")
    args = parser.parse_args()
    if args.hours <= 0:
        parser.error("--hours must be positive")
    protocol, destination = protocol_for(args)
    run = frozen_trainer(args.stage == "warmup", protocol)
    if args.print_protocol:
        print(json.dumps(protocol, indent=2))
        return
    if not args.model_dir or not (args.model_dir / "config.json").is_file():
        parser.error("--model-dir must point to the local pinned Qwen snapshot")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    from molrl.task_aware_curriculum import TaskAwareAPI

    api = None if args.stage == "warmup" else TaskAwareAPI(protocol)
    with (destination / "events.jsonl").open("w", buffering=1) as events:
        def publish(event):
            events.write(json.dumps(event, allow_nan=False) + "\n")

        summary = run(protocol, args.model_dir.resolve(), destination, publish, task_api=api)
    status = summary["status"]
    if status != "complete":
        raise SystemExit(f"RDKit run ended with status {status!r}. See {destination}")
    print(destination)


if __name__ == "__main__":
    main()
