"""Frozen protocol and audits for qualifying versus any-valid scaffold PPO."""

import json
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from molrl.chem import evaluate_smiles
from molrl.diversity_decode import with_concise_scaffold_history, with_ring_request
from molrl.generation import extract_smiles
from molrl.matched import PROMPT, SEEDS, sha
from molrl.ppo import PPOConfig
from molrl.tasks import load_tasks


ARMS = ("qualifying_only", "any_valid")
TRAIN_SEEDS = {"A": 7346800, "B": 7347000}
RUN_NAME = "valid-scaffold-reward-20261117"


def prepare(root, output):
    root, output = Path(root), Path(output)
    path = output / "protocol.json"
    if path.exists():
        return json.loads(path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    _, tasks = load_tasks(root / "configs/tasks_train.yaml")
    old = json.loads((root / "results/matched_qwen_ppo_gpt_20261117/protocol.json").read_text())
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "run_name": RUN_NAME,
        "status": "frozen before training", "model": old["qwen"],
        "tasks": [asdict(t) for t in tasks], "tasks_sha256": sha(root / "configs/tasks_train.yaml"),
        "training_seeds": TRAIN_SEEDS, "arms": list(ARMS),
        "training_settings": {label: asdict(PPOConfig(updates=8, samples_per_prompt=20, seed=seed))
                              for label, seed in TRAIN_SEEDS.items()},
        "training_budget": {"rollouts_per_arm_and_seed": 480, "total_rollouts": 1920,
                            "task_weight": 0.0, "scaffold_weight": 1.0},
        "training_prompt": "Ring request plus all previously discovered qualifying cores, reset every 20-attempt task batch.",
        "training_sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "precision": "BF16"},
        "reward_control": "+1 for first qualifying nonempty scaffold in the task batch, zero otherwise.",
        "reward_challenger": "+1 for first valid nonempty scaffold in the task batch, regardless of task constraints, zero otherwise.",
        "unchanged": ["Task reward weight zero, KL coefficient .05, initialization, optimizer, LoRA, token GAE, batch/order, budget, train/eval prompts and sampling.",
                      "Both prompts retain qualifying-only memory. Reward memory and prompt memory are deliberately separate.",
                      "Invalid SMILES, scoring errors, and empty/acyclic scaffolds receive zero scaffold reward.",
                      "Fresh controls and challengers are trained in one process per seed from identical adapter/value-head states.",
                      "First-rollout prompt/raw-output fingerprints must match between arms."],
        "evaluation": {"prompt_policy": PROMPT, "seeds": SEEDS, "adapter_assignment": old["adapter_assignment"],
                       "sampling": {"temperature": 1.0, "top_p": .95, "max_new_tokens": 64, "precision": "FP16"},
                       "attempts_per_episode": 20, "episodes_per_task_and_arm": 6,
                       "attempts_per_arm": 360, "total_new_evaluation_attempts": 720},
        "compute": {"max_a10_workers": 2, "timeout_seconds_per_worker": 2700, "no_model_downloads": True},
        "reference_comparison": "results/matched_qwen_ppo_gpt_20261117/comparison.json",
        "reference_sha256": sha(root / "results/matched_qwen_ppo_gpt_20261117/comparison.json"),
        "source_sha256": {p: sha(root / p) for p in ["src/molrl/ppo.py", "src/molrl/diversity_decode.py", "src/molrl/generation.py", "src/molrl/chem.py", "src/molrl/evaluate.py"]},
        "limitations": ["Development tasks and adaptively selected evaluation prompt.",
                        "Training retains the previous scaffold-history policy; evaluation adds ring cues to both arms.",
                        "Two PPO training seeds and six inference episodes per task; no significance claim from episode count alone.",
                        "Archived GPT and pretrained scores are references; fresh reward arms form the primary matched comparison."],
    }
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    (output / "tasks.yaml").write_bytes((root / "configs/tasks_train.yaml").read_bytes())
    return protocol


def audit_rollout(records, any_valid, tasks):
    """Independently re-score all sampled molecules and verify reward and prompt state."""
    by_id = {task.id: task for task in tasks}
    seen_rewards, seen_qualifying = defaultdict(set), defaultdict(dict)
    for row in records:
        task = by_id[row["task_id"]]
        expected_prompt = with_concise_scaffold_history(with_ring_request(task.prompt()), list(seen_qualifying[task.id]))
        assert row["generation_prompt"] == expected_prompt
        scored = evaluate_smiles(extract_smiles(row["raw_output"]), task)
        for key in ("valid", "canonical_smiles", "constraints_satisfied", "qualifying_scaffold", "scaffold_smiles"):
            assert getattr(scored, key) == row[key]
        key = scored.scaffold_smiles if any_valid and scored.valid else scored.qualifying_scaffold
        bonus = int(bool(key) and key not in seen_rewards[task.id])
        assert row["scaffold_bonus"] == bonus
        assert row["combined_terminal_reward"] == bonus
        if key:
            seen_rewards[task.id].add(key)
        if scored.qualifying_scaffold:
            seen_qualifying[task.id][scored.qualifying_scaffold] = None
    return {task: len(keys) for task, keys in seen_rewards.items()}


def summarize(root, output):
    root, output = Path(root), Path(output)
    protocol = json.loads((output / "protocol.json").read_text())
    _, tasks = load_tasks(output / "tasks.yaml")
    source_root = output / "frozen_source" if (output / "frozen_source").is_dir() else root
    assert all(sha(source_root / path) == digest for path, digest in protocol["source_sha256"].items())
    points, stats, training_checks = [], {}, {}
    for label in TRAIN_SEEDS:
        summary = json.loads((output / f"seed-{label}/training_summary.json").read_text())
        first = [summary["arms"][arm]["updates"][0]["rollout_trace_sha256"] for arm in ARMS]
        assert first[0] == first[1]
        training_checks[label] = {"initial_rollout_trace_sha256": first[0], "identical_first_rollouts": True,
                                  "initialization": summary["initialization"], "audited_updates": 16}
        for arm in ARMS:
            s = summary["arms"][arm]
            assert len(s["updates"]) == 8 and s["samples"] == 480 and s["task_weight"] == 0.0 and s["scaffold_weight"] == 1.0
            for update in s["updates"]:
                audit_rollout(update["rollout_records"], arm == "any_valid", tasks)
                assert len(update["rollout_records"]) == 60
                assert sum(r["scaffold_bonus"] for r in update["rollout_records"]) == update["scaffold_bonus_events"]
    eval_first_prompts = {}
    from rdkit import rdBase
    with rdBase.BlockLogs():
        for arm in ARMS:
            arm_points, union_m, union_s, qualifying_union_m, qualifying_union_s = [], set(), set(), set(), set()
            for index, seed in enumerate(SEEDS):
                label = protocol["evaluation"]["adapter_assignment"][index]
                folder = output / f"seed-{label}/evaluation/{arm}/episode-{index:02d}"
                summary = json.loads((folder / "summary.json").read_text())
                assert summary["base_seed"] == seed and summary["attempt_budget_per_prompt"] == 20
                rows = [json.loads(s) for s in (folder / "attempts.jsonl").read_text().splitlines()]
                assert len(rows) == 60
                for task in tasks:
                    a = [r for r in rows if r["task_id"] == task.id]
                    assert len(a) == 20
                    key = task.id, index
                    if key in eval_first_prompts:
                        assert a[0]["generation_prompt"] == eval_first_prompts[key]
                    eval_first_prompts[key] = a[0]["generation_prompt"]
                    for row in a:
                        scored = evaluate_smiles(row["extracted_smiles"], task)
                        assert scored.valid == row["valid"] and scored.qualifying_scaffold == row["qualifying_scaffold"]
                        assert scored.canonical_smiles == row["canonical_smiles"]
                    all_m = {r["canonical_smiles"] for r in a if r["valid"]}
                    all_s = {r["scaffold_smiles"] for r in a if r["valid"] and r["scaffold_smiles"]}
                    good_m = {r["canonical_smiles"] for r in a if r["constraints_satisfied"]}
                    good_s = {r["qualifying_scaffold"] for r in a if r["qualifying_scaffold"]}
                    union_m |= all_m
                    union_s |= all_s
                    qualifying_union_m |= good_m
                    qualifying_union_s |= good_s
                    point = {"arm": arm, "task_id": task.id, "episode_index": index, "adapter": label,
                             "valid_molecules": len(all_m), "valid_scaffolds": len(all_s),
                             "qualifying_molecules": len(good_m), "vtc": len(good_s),
                             "valid": sum(r["valid"] for r in a), "on_spec": sum(r["constraints_satisfied"] for r in a),
                             "generation_errors": sum(bool(r["generation_error"]) for r in a), "attempts": 20}
                    arm_points.append(point)
            stats[arm] = {"episodes": 18, "attempts": 360,
                          **{f"mean_{key}": mean(p[key] for p in arm_points) for key in ["valid_molecules", "valid_scaffolds", "qualifying_molecules", "vtc"]},
                          "validity_rate": sum(p["valid"] for p in arm_points) / 360,
                          "constraint_satisfaction_rate": sum(p["on_spec"] for p in arm_points) / 360,
                          "mean_task_reward": sum(p["on_spec"] for p in arm_points) / 360,
                          "generation_errors": sum(p["generation_errors"] for p in arm_points),
                          "global_unique_valid_molecules_at_360": len(union_m), "global_unique_valid_scaffolds_at_360": len(union_s),
                          "global_unique_qualifying_molecules_at_360": len(qualifying_union_m),
                          "global_unique_qualifying_scaffolds_at_360": len(qualifying_union_s)}
            points += arm_points
    result = {"protocol": protocol, "aggregate": stats, "individual_episodes": points, "training_audits": training_checks,
              "training_rollouts_audited": 1920, "evaluation_attempts_rescored": 720,
              "identical_initial_evaluation_task_prompts": len(eval_first_prompts)}
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
