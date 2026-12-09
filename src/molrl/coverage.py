"""Compute exact molecule coverage from scored attempt records."""

from collections import defaultdict
import json
from statistics import mean


def qualifying_molecules_by_prompt(records):
    by_prompt = defaultdict(set)
    for row in records:
        molecules = by_prompt[row["task_id"]]
        if row["valid"] and row["constraints_satisfied"] and row["canonical_smiles"]:
            molecules.add(row["canonical_smiles"])
    return dict(by_prompt)


def aggregate_molecule_coverage(by_prompt):
    counts = [len(molecules) for molecules in by_prompt.values()]
    return {
        "macro_mean_unique_qualifying_molecules_at_budget": mean(counts) if counts else 0.0,
        "sum_of_per_prompt_unique_qualifying_molecules_at_budget": sum(counts),
        "global_unique_qualifying_molecules_across_prompts": len(set().union(*by_prompt.values())),
    }


def load_attempts(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def add_molecule_coverage(summary, attempts):
    by_prompt = qualifying_molecules_by_prompt(attempts)
    summary["aggregate"].update(aggregate_molecule_coverage(by_prompt))
    for prompt in summary["per_prompt"]:
        prompt["unique_qualifying_molecules_at_budget"] = len(by_prompt.get(prompt["task_id"], ()))
