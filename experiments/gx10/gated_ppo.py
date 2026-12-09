"""Calibrate and pilot a binary Uni-Dock–Boltz-2 reward on human KRAS G12D."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic


DOCKING_CUTOFF = -9.0
BINDER_CUTOFF = 0.50
UPDATES = 3


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class BoltzVerifier:
    def __init__(self, inputs, output):
        self.config = read(inputs / "verifier.json")
        self.config["template"]["templates"][0]["cif"] = str(inputs / "7RPZ_template_protein_only.cif")
        self.output = output
        self.cache_path = output / "boltz-scores.json"
        self.scores = read(self.cache_path) if self.cache_path.exists() else {}
        self.new_calls = 0

    def score(self, canonicals):
        keys = list(dict.fromkeys(canonicals))
        missing = [key for key in keys if key not in self.scores]
        if not missing:
            return {key: self.scores[key] for key in keys}
        names = {f"ligand_{sha256(smiles.encode()).hexdigest()[:20]}": smiles for smiles in missing}
        batch_id = sha256(json.dumps(list(names)).encode()).hexdigest()[:20]
        root = self.output / "boltz-runs" / batch_id
        input_dir = root / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        for name, smiles in names.items():
            config = deepcopy(self.config["template"])
            config["sequences"][1]["ligand"]["smiles"] = smiles
            write(input_dir / f"{name}.yaml", config)

        started = monotonic()
        subprocess.run(
            ["boltz", "predict", str(input_dir), "--out_dir", str(root / "output"),
             "--cache", str(self.output / "boltz-model-cache"), *self.config["cli_args"]],
            check=True, timeout=3 * 3600,
        )
        predictions = root / "output/boltz_results_inputs/predictions"
        for name, smiles in names.items():
            value = read(predictions / name / f"affinity_{name}.json")["affinity_probability_binary"]
            if not 0 <= value <= 1:
                raise ValueError(f"Invalid Boltz-2 score for {name}")
            self.scores[smiles] = value
        self.new_calls += len(missing)
        write(self.cache_path, self.scores)
        elapsed = monotonic() - started
        print(f"Boltz-2 scored {len(missing)} new complexes in {elapsed:.1f}s", flush=True)
        return {key: self.scores[key] for key in keys}


def calibrate(verifier, output):
    rows = verifier.config["calibration"]
    control = verifier.config["control"]
    assert all(row["unidock_score"] <= DOCKING_CUTOFF for row in rows)
    scores = verifier.score([control] + [row["canonical"] for row in rows])
    result_rows = [
        dict(row, boltz2_score=scores[row["canonical"]], joint_pass=scores[row["canonical"]] >= BINDER_CUTOFF)
        for row in rows
    ]
    hits = sum(row["joint_pass"] for row in result_rows)
    report = dict(
        target="human KRAS G12D, 7RPZ GDP-bound state", unidock_cutoff=DOCKING_CUTOFF,
        boltz2_cutoff=BINDER_CUTOFF, positive_control_score=scores[control],
        joint_passes=hits, candidates=len(rows), results=result_rows,
        proceed_to_ppo=bool(hits and scores[control] >= BINDER_CUTOFF),
    )
    write(output / "calibration.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}), flush=True)
    if scores[control] < BINDER_CUTOFF:
        raise RuntimeError("Boltz-2 positive control failed the frozen threshold")
    if not hits:
        write(output / "summary.json", {
            "status": "calibration complete; no positive reward in the pilot",
            "joint_passes": hits, "calibration_candidates": len(rows), "ppo_updates": 0,
        })


def train(verifier, inputs, base, output):
    import torch
    from docking_core import DockingBatcher, DockingPPO
    from run_kras_docking_followup import DockingEngine
    from molrl.string_curriculum_train import run

    class GatedPPO(DockingPPO):
        metric_key = "joint_pass_molecules"

        def evaluation_spec(self, stage):
            return dict(episodes_per_history_condition=8, history_conditions=["empty"], prefilled_size=0)

        def score_batch(self, responses, histories, stage):
            rows = super().score_batch(responses, histories, stage)
            eligible = [row["canonical"] for row in rows if row["hit"] and not row["repeat"]]
            if eligible:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            scores = verifier.score(eligible)
            for row in rows:
                score = scores.get(row.get("canonical")) if row["hit"] and not row["repeat"] else None
                row["boltz2_score"] = score
                row["joint_pass"] = score is not None and score >= BINDER_CUTOFF
                row["reward"] = float(row["joint_pass"])
            return rows

        def episode_summary(self, rows, initial):
            result = super().episode_summary(rows, initial)
            positives = sum(row["joint_pass"] for row in rows)
            return dict(result, joint_pass_molecules=positives, full_twenty=positives == len(rows))

    assert torch.cuda.is_available(), "The queue worker cannot see CUDA"
    engine = DockingEngine()
    engine.initialize()
    reference = engine.reference()
    write(output / "unidock-reference.json", reference)
    if reference["score"] > DOCKING_CUTOFF:
        raise RuntimeError("Uni-Dock positive control failed the frozen cutoff")
    print(f"Uni-Dock GX10 positive control: {reference['score']:.3f} (archived: -11.916)", flush=True)
    api = GatedPPO(DockingBatcher(engine, reference["connectivity"]),
                   verifier.config["prompt"], DOCKING_CUTOFF)

    original = read(base / "inputs/downstream.json")
    adapter = inputs / "adapter"
    protocol = dict(
        model=original["model"], revision=original["revision"], seed=original["seed"],
        initialization_seed=original["initialization_seed"], evaluation_seed=22191406,
        deadline_utc=(datetime.now(timezone.utc) + timedelta(days=2)).isoformat(),
        settings=dict(original["settings"], rollout_progress_interval=5, replay_logit_chunk_size=32),
        baseline_evaluations=[dict(name="before_gated_ppo", stage="qualification")],
        phases=[dict(name="gated", stage="qualification", reset=True, updates=UPDATES,
                     checkpoints=[UPDATES], adapter_path=str(adapter),
                     adapter_file_sha256=sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
                     evaluation_plan={str(UPDATES): [dict(name="after_gated_ppo", stage="qualification")]})],
    )
    job = output / "ppo"
    job.mkdir()
    write(job / "protocol.json", protocol)
    records = []

    def publish(event):
        with (job / "events.jsonl").open("a") as file:
            file.write(json.dumps(event, allow_nan=False) + "\n")
        if event["kind"] == "update":
            row = event["row"]
            report = {key: row[key] for key in ("update", "optimizer_steps", "seconds", "rollout_seconds")}
            report["joint_passes"] = sum(e["joint_pass_molecules"] for e in row["episodes"])
            records.append(report)
            print(json.dumps(report), flush=True)

    summary = run(protocol, base / "model", job, publish, task_api=api)
    if summary["status"] != "complete" or len(records) != UPDATES:
        raise RuntimeError(f"Gated PPO did not finish: {summary['status']}")
    assessment = {}
    for name in ("before_gated_ppo", "after_gated_ppo"):
        episodes = read(job / "evaluation" / name / "empty.json")
        assert len(episodes) == 8 and all(len(e["rows"]) == 20 for e in episodes)
        assessment[name] = dict(
            attempts=160,
            passing_episodes=sum(bool(e["joint_pass_molecules"]) for e in episodes),
            joint_passes=sum(e["joint_pass_molecules"] for e in episodes),
        )
    report = dict(status="complete", updates=records, evaluation=assessment,
                  new_boltz_complexes_during_ppo_and_evaluation=verifier.new_calls)
    write(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    inputs, base, output = map(Path, sys.argv[2:])
    verifier = BoltzVerifier(inputs, output)
    if mode == "calibrate":
        calibrate(verifier, output)
    elif mode == "train":
        train(verifier, inputs, base, output)
    else:
        raise ValueError(f"Unknown stage 3 mode: {mode}")
