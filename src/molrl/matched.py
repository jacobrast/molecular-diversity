"""Frozen protocol and scoring for the repeated Qwen/PPO/GPT comparison."""

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from molrl.diversity_decode import ScaffoldFeedback
from molrl.evaluate import evaluate_tasks, save_run
from molrl.generation import GenerationResult
from molrl.tasks import load_tasks


SEEDS = [8_400_000 + i * 1_000_003 for i in range(6)]
ARMS = ("qwen_pretrained", "qwen_scaffold_ppo", "gpt_sol")
PROMPT = dict(style="ring_cues_with_feedback", feedback_every=1, request_ring=True)
ADAPTERS = {
    "A": "results/overnight_extended/screen-100/adapters/diversity_only",
    "B": "results/overnight_extended/screen-101/adapters/diversity_only",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root, output):
    root, output = Path(root), Path(output)
    if (output / "protocol.json").exists():
        return json.loads((output / "protocol.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    split, tasks = load_tasks(root / "configs/tasks_train.yaml")
    assert split == "development"
    adapters = {}
    for key, directory in ADAPTERS.items():
        path = root / directory
        training_path = path.parent.parent / "training_summary.json"
        training = json.loads(training_path.read_text())
        adapters[key] = {
            "directory": directory, "sha256": sha(path / "adapter_model.safetensors"),
            "config_sha256": sha(path / "adapter_config.json"),
            "training_summary": str(training_path.relative_to(root)),
            "train_seed": training["settings"]["seed"], "updates": 8,
            "task_weight": 0, "scaffold_weight": 1,
            "training_prompt": training["scaffold_conditioning"],
        }
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "frozen before scored generation",
        "arms": list(ARMS), "tasks": [asdict(task) for task in tasks], "split": split,
        "tasks_sha256": sha(root / "configs/tasks_train.yaml"),
        "episodes_per_task_per_arm": 6, "attempts_per_episode": 20, "attempts_per_arm": 360,
        "episode_base_seeds": SEEDS, "seed_schedule": "base + 100000 * task_index + attempt",
        "adapter_assignment": ["A" if i % 2 == 0 else "B" for i in range(6)],
        "prompt_policy": PROMPT,
        "prompt_selection": "Frozen policy that produced the earlier 12-scaffold Qwen episode; selected on prior development screens, not proven optimal.",
        "history": "Reset per task/episode; contains only that model's earlier qualifying nonempty scaffolds.",
        "qwen": {"model_name": "Qwen/Qwen3-4B-Instruct-2507", "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
                 "temperature": 1.0, "top_p": .95, "max_new_tokens": 64, "thinking": False, "dtype": "FP16"},
        "gpt": {"model": "gpt-6-sol", "reasoning_effort": "low", "provider": "existing Codex CLI sign-in",
                "sampling_seed": None, "decoding": "serving defaults; no exposed sampling seed or token cap",
                "new_request_per_attempt": True, "max_concurrent_requests": 3},
        "ppo_adapters": adapters,
        "source_hashes": {name: sha(root / name) for name in [
            "src/molrl/generation.py", "src/molrl/diversity_decode.py", "src/molrl/chem.py", "src/molrl/evaluate.py"]},
        "compute": {"max_a10_workers": 1, "gpu_timeout_seconds": 1800, "no_model_downloads": True, "new_training": False},
        "metrics": {"episode_vtc": "integer distinct qualifying nonempty Bemis-Murcko cores among exactly 20 attempts",
                    "molecules": "distinct qualifying canonical isomeric SMILES, including acyclic molecules",
                    "rate_denominator": "all 20 attempts, including repeats, invalid outputs and transport failures",
                    "mean": "unweighted mean over task/episode blocks; individual points remain integers"},
        "limits": ["Development evaluation after adaptive prompt selection.",
                   "Existing PPO was trained with full scaffold history; the ring-cue evaluation is prompt transfer.",
                   "Two PPO training seeds, balanced across episode indices; no checkpoint selection on new outcomes.",
                   "Cross-model comparison matches tasks, user-prompt policy and attempt budget, not hidden system instructions or decoding.",
                   "GPT episodes have no controllable model sampling seed.",
                   "Unscored access checks are excluded; scored attempts are never rerolled to replace failures."],
    }
    (output / "tasks.yaml").write_bytes((root / "configs/tasks_train.yaml").read_bytes())
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return protocol


def run_episode(backend, tasks, index, arm):
    generator = ScaffoldFeedback(backend, tasks, **PROMPT)
    records, summary = evaluate_tasks(tasks, generator, attempt_budget=20, base_seed=SEEDS[index])
    for row in records:
        row.update(comparison_arm=arm, episode_index=index)
    summary.update(comparison_arm=arm, episode_index=index)
    if arm == "qwen_scaffold_ppo":
        summary["ppo_training_seed_label"] = "A" if index % 2 == 0 else "B"
    return records, summary


def save_episode(output, arm, index, records, summary):
    destination = Path(output) / arm / f"episode-{index:02d}"
    destination.mkdir(parents=True, exist_ok=False)
    save_run(records, summary, destination, resolved_config={
        "protocol": "../../protocol.json", "arm": arm, "episode_index": index,
        "episode_base_seed": SEEDS[index], "prompt_policy": PROMPT,
    })


class LedgerGenerator:
    """Persist every received model attempt and replay it on an interrupted resume."""

    def __init__(self, generator, path):
        self.generator = generator
        self.model_name, self.settings = generator.model_name, generator.settings
        self.path = Path(path)
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                key = (row["task_id"], row["attempt"], row["seed"])
                assert key not in self.cache, key
                self.cache[key] = row

    def generate(self, prompt, *, task_id, attempt, seed):
        key = task_id, attempt, seed
        if key in self.cache:
            row = self.cache[key]
            assert row["prompt"] == prompt, "Refusing to replay a changed prompt"
            return GenerationResult(**row["result"])
        result = self.generator.generate(prompt, task_id=task_id, attempt=attempt, seed=seed)
        row = dict(task_id=task_id, attempt=attempt, seed=seed, prompt=prompt, result=asdict(result))
        with self.path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
        self.cache[key] = row
        return result


def summarize(output):
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text())
    points, totals = [], {}
    expected_tasks = [task["id"] for task in protocol["tasks"]]
    for arm in ARMS:
        arm_points = []
        for index, seed in enumerate(SEEDS):
            path = output / arm / f"episode-{index:02d}"
            summary = json.loads((path / "summary.json").read_text())
            assert summary["base_seed"] == seed and summary["attempt_budget_per_prompt"] == 20
            assert [task["task_id"] for task in summary["per_prompt"]] == expected_tasks
            records = [json.loads(line) for line in (path / "attempts.jsonl").read_text().splitlines()]
            assert len(records) == 60
            for task in summary["per_prompt"]:
                rows = [row for row in records if row["task_id"] == task["task_id"]]
                assert len(rows) == 20
                vtc = len({row["qualifying_scaffold"] for row in rows if row["qualifying_scaffold"]})
                molecules = len({row["canonical_smiles"] for row in rows if row["valid"] and row["constraints_satisfied"]})
                assert vtc == task["vtc_at_budget"] and 0 <= vtc <= 20
                point = dict(arm=arm, episode_index=index, base_seed=seed, task_id=task["task_id"],
                             vtc=vtc, molecules=molecules, valid=sum(row["valid"] for row in rows),
                             on_spec=sum(row["constraints_satisfied"] for row in rows),
                             generation_errors=sum(bool(row["generation_error"]) for row in rows), attempts=20)
                if arm == "qwen_scaffold_ppo":
                    point["adapter"] = protocol["adapter_assignment"][index]
                arm_points.append(point)
        totals[arm] = dict(episode_count=len(arm_points), attempts=360,
                          mean_vtc=mean(p["vtc"] for p in arm_points),
                          mean_molecules=mean(p["molecules"] for p in arm_points),
                          validity_rate=sum(p["valid"] for p in arm_points) / 360,
                          constraint_satisfaction_rate=sum(p["on_spec"] for p in arm_points) / 360,
                          mean_task_reward=sum(p["on_spec"] for p in arm_points) / 360,
                          generation_errors=sum(p["generation_errors"] for p in arm_points))
        points.extend(arm_points)
    paired = []
    for task in expected_tasks:
        for index in range(6):
            pair = {p["arm"]: p for p in points if p["task_id"] == task and p["episode_index"] == index}
            paired.append(dict(task_id=task, episode_index=index,
                               delta_vtc=pair["qwen_scaffold_ppo"]["vtc"] - pair["qwen_pretrained"]["vtc"],
                               delta_molecules=pair["qwen_scaffold_ppo"]["molecules"] - pair["qwen_pretrained"]["molecules"]))
    result = dict(protocol=protocol, aggregate=totals, individual_episodes=points, paired_qwen_ppo_effects=paired)
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
