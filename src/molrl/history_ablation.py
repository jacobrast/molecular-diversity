"""Frozen all-valid-history experiment: separate prompting from PPO effects."""

import json
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from molrl.chem import evaluate_smiles
from molrl.diversity_decode import ScaffoldFeedback, with_concise_scaffold_history, with_ring_request
from molrl.evaluate import evaluate_tasks
from molrl.generation import extract_smiles
from molrl.matched import PROMPT, SEEDS, sha
from molrl.ppo import PPOConfig
from molrl.tasks import load_tasks

TRAIN_ARMS = ("qualifying_history", "all_valid_history")
ARMS = tuple(f"{method}_{scope}" for scope in TRAIN_ARMS for method in ("pretrained", "ppo"))
TRAIN_SEEDS = {"A": 7346800, "B": 7347000}
RUN_NAME = "visible-valid-history-20261117"
SOURCE = ["src/molrl/ppo.py", "src/molrl/diversity_decode.py", "src/molrl/history_ablation.py",
          "src/molrl/generation.py", "src/molrl/chem.py", "src/molrl/evaluate.py", "src/molrl/matched.py",
          "modal_visible_history.py"]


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
        "status": "frozen before training", "model": old["qwen"], "arms": ARMS,
        "tasks": [asdict(t) for t in tasks], "tasks_sha256": sha(root / "configs/tasks_train.yaml"),
        "training_seeds": TRAIN_SEEDS,
        "training_settings": {label: asdict(PPOConfig(updates=8, samples_per_prompt=20, seed=seed))
                              for label, seed in TRAIN_SEEDS.items()},
        "training_budget": {"rollouts_per_arm_and_seed": 480, "total_rollouts": 1920,
                            "task_weight": 0.0, "scaffold_weight": 1.0},
        "reward": "+1 for first valid nonempty scaffold per 20-attempt task batch, zero for repeats, invalid, empty; ignores descriptor constraints in both arms.",
        "history": {"qualifying_history": "All previous qualifying nonempty scaffolds; off-spec reward history hidden.",
                    "all_valid_history": "All previous valid nonempty scaffolds, including off-spec; complete reward-relevant archive visible."},
        "training_prompt": "Ring request plus concise full scaffold history with per-arm eligibility, reset every task batch.",
        "training_sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "precision": "BF16"},
        "evaluation": {"prompt_policy": PROMPT, "seeds": SEEDS, "adapter_assignment": old["adapter_assignment"],
                       "history": "Same eligibility as training, reset each task episode. All-valid cores labelled valid rather than successful.",
                       "sampling": {"temperature": 1.0, "top_p": .95, "max_new_tokens": 64, "precision": "FP16"},
                       "attempts_per_episode": 20, "episodes_per_task_and_arm": 6,
                       "attempts_per_arm": 360, "total_new_evaluation_attempts": 1440},
        "unchanged": ["Zero task reward, scaffold weight 1, learning rate 1e-5, KL .05, token GAE, initialization, optimizer and budget.",
                      "Same initial adapter/value-head tensors within each seed; prompts may diverge after off-spec valid scaffolds.",
                      "No new GPT calls; pretrained controls use both history policies to isolate inference-only prompting from PPO.",
                      "Training uses concise full history; evaluation retains the prior frozen ring-cue policy for both scopes."],
        "compute": {"max_a10_workers": 2, "timeout_seconds_per_worker": 2700, "no_model_downloads": True},
        "source_sha256": {p: sha(root / p) for p in SOURCE},
        "limitations": ["Development tasks, adaptively selected prompting, only two PPO seeds.",
                        "All-valid means nonempty scaffold history, not full molecular strings, invalid outputs, or descriptor feedback.",
                        "Training and evaluation differ in cue wording and BF16/FP16, identically across scopes.",
                        "Archived runs need not reproduce bit for bit; primary comparisons use fresh controls.",
                        "An eight-update pilot cannot establish an asymptotic failure of PPO."],
    }
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    (output / "tasks.yaml").write_bytes((root / "configs/tasks_train.yaml").read_bytes())
    for p in SOURCE:
        dest = output / "frozen_source" / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((root / p).read_bytes())
    return protocol


def audit_rollout(records, all_valid_history, tasks):
    """Recompute reward and every sent training prompt from raw outputs."""
    by_id = {t.id: t for t in tasks}
    reward_seen, prompt_seen = defaultdict(set), defaultdict(dict)
    counts = defaultdict(int)
    for row in records:
        task = by_id[row["task_id"]]
        assert row["generation_prompt"] == with_concise_scaffold_history(with_ring_request(task.prompt()), list(prompt_seen[task.id]))
        scored = evaluate_smiles(extract_smiles(row["raw_output"]), task)
        for key in ("valid", "canonical_smiles", "constraints_satisfied", "qualifying_scaffold", "scaffold_smiles"):
            assert getattr(scored, key) == row[key]
        key = scored.scaffold_smiles if scored.valid else None
        bonus = int(bool(key) and key not in reward_seen[task.id])
        assert row["scaffold_bonus"] == row["combined_terminal_reward"] == bonus
        if key:
            reward_seen[task.id].add(key)
        if bonus:
            counts[task.id] += 1
        history_key = key if all_valid_history else scored.qualifying_scaffold
        if history_key:
            prompt_seen[task.id][history_key] = None
        if all_valid_history:
            assert set(prompt_seen[task.id]) == reward_seen[task.id]
    return dict(counts)


def run_episode(backend, tasks, index, arm):
    all_valid = arm.endswith("all_valid_history")
    generator = ScaffoldFeedback(backend, tasks, **PROMPT, history_any_valid_scaffolds=all_valid)
    records, summary = evaluate_tasks(tasks, generator, attempt_budget=20, base_seed=SEEDS[index])
    for row in records:
        row.update(comparison_arm=arm, episode_index=index)
    summary.update(comparison_arm=arm, episode_index=index)
    return records, summary


def summarize(root, output):
    root, output = Path(root), Path(output)
    protocol = json.loads((output / "protocol.json").read_text())
    _, tasks = load_tasks(output / "tasks.yaml")
    assert all(sha(output / "frozen_source" / p) == digest for p, digest in protocol["source_sha256"].items())
    points, stats, training_checks = [], {}, {}
    from rdkit import rdBase
    with rdBase.BlockLogs():
        for label in TRAIN_SEEDS:
            s = json.loads((output / f"seed-{label}/training_summary.json").read_text())
            check = {"initialization": s["initialization"], "arms": {}}
            for arm in TRAIN_ARMS:
                a = s["arms"][arm]
                assert len(a["updates"]) == 8 and a["samples"] == 480 and a["task_weight"] == 0 and a["scaffold_weight"] == 1
                for update in a["updates"]:
                    counts = audit_rollout(update["rollout_records"], arm == "all_valid_history", tasks)
                    assert len(update["rollout_records"]) == 60
                    assert sum(counts.values()) == update["scaffold_bonus_events"]
                check["arms"][arm] = {"updates_audited": 8, "rollouts": 480,
                                       **{k:a[k] for k in ("rollouts_per_second", "optimization_seconds", "lora_max_abs_delta", "peak_reserved_gib")}}
            training_checks[label] = check
        for arm in ARMS:
            arm_points, unions = [], {key:set() for key in ("valid_molecules", "valid_scaffolds", "qualifying_molecules", "qualifying_scaffolds")}
            for index, seed in enumerate(SEEDS):
                label = protocol["evaluation"]["adapter_assignment"][index]
                folder = output / f"seed-{label}/evaluation/{arm}/episode-{index:02d}"
                summary = json.loads((folder / "summary.json").read_text())
                assert summary["base_seed"] == seed and summary["attempt_budget_per_prompt"] == 20
                rows = [json.loads(s) for s in (folder / "attempts.jsonl").read_text().splitlines()]
                assert len(rows) == 60
                # Replay each complete episode through the feedback state machine.
                class Replay:
                    model_name = "audit-replay"
                    settings = {"backend": "fixture-audit-only"}
                    def generate(self, prompt, *, task_id, attempt, seed):
                        from molrl.generation import GenerationResult
                        row = next(r for r in rows if r["task_id"] == task_id and r["attempt"] == attempt)
                        assert row["generation_prompt"] == prompt
                        assert row["seed"] == seed
                        return GenerationResult(row["raw_output"], generation_error=row["generation_error"])
                run_episode(Replay(), tasks, index, arm)
                for task in tasks:
                    a = [r for r in rows if r["task_id"] == task.id]
                    assert len(a) == 20 and [r["attempt"] for r in a] == list(range(1, 21))
                    for row in a:
                        scored = evaluate_smiles(row["extracted_smiles"], task)
                        for key in ("valid", "canonical_smiles", "constraints_satisfied", "qualifying_scaffold", "scaffold_smiles"):
                            assert getattr(scored, key) == row[key]
                    sets = {"valid_molecules": {r["canonical_smiles"] for r in a if r["valid"]},
                            "valid_scaffolds": {r["scaffold_smiles"] for r in a if r["valid"] and r["scaffold_smiles"]},
                            "qualifying_molecules": {r["canonical_smiles"] for r in a if r["constraints_satisfied"]},
                            "qualifying_scaffolds": {r["qualifying_scaffold"] for r in a if r["qualifying_scaffold"]}}
                    for key in unions:
                        unions[key] |= sets[key]
                    arm_points.append({"arm": arm, "task_id": task.id, "episode_index": index, "adapter": label,
                                       "valid_molecules": len(sets["valid_molecules"]), "valid_scaffolds": len(sets["valid_scaffolds"]),
                                       "qualifying_molecules": len(sets["qualifying_molecules"]), "vtc": len(sets["qualifying_scaffolds"]),
                                       "valid": sum(r["valid"] for r in a), "on_spec": sum(r["constraints_satisfied"] for r in a),
                                       "generation_errors": sum(bool(r["generation_error"]) for r in a), "attempts": 20})
            stats[arm] = {"episodes": 18, "attempts": 360,
                          **{f"mean_{k}": mean(p[k] for p in arm_points) for k in ("valid_molecules", "valid_scaffolds", "qualifying_molecules", "vtc")},
                          "validity_rate": sum(p["valid"] for p in arm_points) / 360,
                          "constraint_satisfaction_rate": sum(p["on_spec"] for p in arm_points) / 360,
                          "mean_task_reward": sum(p["on_spec"] for p in arm_points) / 360,
                          "generation_errors": sum(p["generation_errors"] for p in arm_points),
                          **{f"global_unique_{k}_at_360": len(v) for k,v in unions.items()}}
            points += arm_points
    effects = {}
    for scope in TRAIN_ARMS:
        pre, ppo = stats[f"pretrained_{scope}"], stats[f"ppo_{scope}"]
        effects[scope] = {k:ppo[k]-pre[k] for k in pre if k.startswith("mean_") or k.endswith("_rate")}
    result = {"protocol": protocol, "aggregate": stats, "individual_episodes": points,
              "rl_effects_by_history": effects, "training_audits": training_checks,
              "training_rollouts_audited": 1920, "evaluation_attempts_rescored": 1440,
              "evaluation_prompt_histories_replayed": 72}
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
