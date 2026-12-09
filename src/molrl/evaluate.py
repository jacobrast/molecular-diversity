from __future__ import annotations

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from rdkit import rdBase

from molrl.chem import evaluate_smiles
from molrl.coverage import aggregate_molecule_coverage, qualifying_molecules_by_prompt
from molrl.generation import GenerationResult, Generator, extract_smiles
from molrl.tasks import MoleculeTask


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def evaluate_tasks(
    tasks: list[MoleculeTask],
    generator: Generator,
    *,
    attempt_budget: int,
    base_seed: int,
    empty_scaffold_policy: str = "exclude",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if attempt_budget <= 0:
        raise ValueError("attempt_budget must be positive")

    records: list[dict[str, Any]] = []
    for task_index, task in enumerate(tasks):
        prompt = task.prompt()
        for attempt in range(1, attempt_budget + 1):
            seed = base_seed + task_index * 100_000 + attempt
            try:
                generated = generator.generate(
                    prompt, task_id=task.id, attempt=attempt, seed=seed
                )
            except Exception as exc:
                generated = GenerationResult(
                    raw_output="",
                    generation_error=f"uncaught generator exception: {type(exc).__name__}: {exc}",
                )
            extracted = extract_smiles(generated.text_for_scoring)
            scored = evaluate_smiles(
                extracted, task, empty_scaffold_policy=empty_scaffold_policy
            )
            records.append(
                {
                    "task_id": task.id,
                    "split": task.split,
                    "task_description": task.description,
                    "prompt": prompt,
                    "generation_prompt": generated.prompt_used or prompt,
                    "attempt": attempt,
                    "seed": seed,
                    "model": generator.model_name,
                    "decoding_settings": generator.settings,
                    "raw_output": generated.raw_output,
                    "final_output": generated.final_output,
                    "input_tokens": generated.input_tokens,
                    "output_tokens": generated.output_tokens,
                    "reasoning_complete": generated.reasoning_complete,
                    "reasoning_forced": generated.reasoning_forced,
                    "batch_seed": generated.batch_seed,
                    "batch_index": generated.batch_index,
                    "generation_error": generated.generation_error,
                    "extracted_smiles": extracted,
                    **scored.to_dict(),
                    "diversity_bonus": None,
                    "combined_reward": None,
                }
            )

    qualifying_molecules = qualifying_molecules_by_prompt(records)
    per_prompt: list[dict[str, Any]] = []
    for task in tasks:
        task_records = [row for row in records if row["task_id"] == task.id]
        valid_count = sum(bool(row["valid"]) for row in task_records)
        satisfied_count = sum(bool(row["constraints_satisfied"]) for row in task_records)
        on_spec_acyclic_count = sum(
            row["constraints_satisfied"] and row["scaffold_smiles"] == ""
            for row in task_records
        )
        qualifying_scaffolds = {
            str(row["qualifying_scaffold"])
            for row in task_records
            if row["qualifying_scaffold"] is not None
        }
        valid_molecules = {
            str(row["canonical_smiles"])
            for row in task_records
            if row["valid"] and row["canonical_smiles"] is not None
        }
        vtc = len(qualifying_scaffolds)
        per_prompt.append(
            {
                "task_id": task.id,
                "split": task.split,
                "attempt_budget": attempt_budget,
                "attempts_recorded": len(task_records),
                "valid_count": valid_count,
                "validity_rate": _rate(valid_count, len(task_records)),
                "validity_rate_denominator": "all attempts",
                "constraint_satisfied_count": satisfied_count,
                "constraint_satisfaction_rate": _rate(satisfied_count, len(task_records)),
                "constraint_satisfaction_rate_denominator": "all attempts",
                "constraint_satisfaction_rate_given_valid": _rate(
                    satisfied_count, valid_count
                ),
                "on_spec_acyclic_count": on_spec_acyclic_count,
                "acyclic_rate_given_on_spec": (
                    on_spec_acyclic_count / satisfied_count if satisfied_count else None
                ),
                "task_reward_mean": mean(float(row["task_reward"]) for row in task_records),
                "task_reward_definition": "1 iff valid and every inclusive constraint passes; else 0",
                "unique_valid_canonical_molecules": len(valid_molecules),
                "unique_qualifying_molecules_at_budget": len(qualifying_molecules[task.id]),
                "vtc_at_budget": vtc,
                "unique_qualifying_scaffolds_at_budget": {
                    "budget": attempt_budget,
                    "count": vtc,
                    "is_same_quantity_as_vtc_at_budget": True,
                },
                "qualifying_scaffolds": sorted(qualifying_scaffolds),
            }
        )

    all_qualifying = {
        str(row["qualifying_scaffold"])
        for row in records
        if row["qualifying_scaffold"] is not None
    }
    total_valid = sum(bool(row["valid"]) for row in records)
    total_satisfied = sum(bool(row["constraints_satisfied"]) for row in records)
    total_on_spec_acyclic = sum(row["on_spec_acyclic_count"] for row in per_prompt)
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_provenance": {
            "kind": "fixture" if generator.settings.get("backend") == "fixture" else "model",
            "is_actual_model_result": generator.settings.get("backend") != "fixture",
            "warning": (
                "Synthetic fixture outputs for pipeline verification; not model results."
                if generator.settings.get("backend") == "fixture"
                else None
            ),
        },
        "model": generator.model_name,
        "decoding_settings": generator.settings,
        "base_seed": base_seed,
        "seed_schedule": "base_seed + 100000 * zero_based_prompt_index + one_based_attempt",
        "attempt_budget_per_prompt": attempt_budget,
        "empty_scaffold_policy": empty_scaffold_policy,
        "task_reward_has_diversity_bonus": False,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "rdkit": rdBase.rdkitVersion,
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "pyyaml": _package_version("PyYAML"),
        },
        "per_prompt": per_prompt,
        "aggregate": {
            "prompt_count": len(tasks),
            "total_attempts": len(records),
            "valid_count": total_valid,
            "micro_validity_rate": _rate(total_valid, len(records)),
            "micro_validity_rate_denominator": "all attempts across prompts",
            "constraint_satisfied_count": total_satisfied,
            "micro_constraint_satisfaction_rate": _rate(total_satisfied, len(records)),
            "micro_constraint_satisfaction_rate_denominator": "all attempts across prompts",
            "on_spec_acyclic_count": total_on_spec_acyclic,
            "micro_acyclic_rate_given_on_spec": (
                total_on_spec_acyclic / total_satisfied if total_satisfied else None
            ),
            "macro_mean_task_reward": mean(row["task_reward_mean"] for row in per_prompt),
            "macro_mean_vtc_at_budget": mean(row["vtc_at_budget"] for row in per_prompt),
            "sum_of_per_prompt_vtc_at_budget": sum(row["vtc_at_budget"] for row in per_prompt),
            "global_unique_qualifying_scaffolds_across_prompts": len(all_qualifying),
            **aggregate_molecule_coverage(qualifying_molecules),
            "aggregation_note": (
                "Headline aggregate is the unweighted mean of per-prompt VTC. The sum counts "
                "a scaffold once per prompt where it qualifies; the global count deduplicates "
                "across prompts and is descriptive only."
            ),
        },
    }
    return records, summary


def save_run(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: str | Path,
    *,
    resolved_config: dict[str, Any],
) -> tuple[Path, Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = output_dir / "attempts.jsonl"
    summary_path = output_dir / "summary.json"
    config_path = output_dir / "resolved_config.json"
    attempts_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records)
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    config_path.write_text(json.dumps(resolved_config, indent=2, sort_keys=True) + "\n")
    return attempts_path, summary_path, config_path

