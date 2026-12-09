"""Measure candidate selection and optionally reward it in the PPO objective."""

from molrl.canonical_curriculum import parse
from molrl.trace_candidate_diversity import extract_smiles_mentions
from molrl.trace_validity import score_trace_feedback


def selection_metrics(episodes, api, *, bonus=0.0):
    attempts = opportunities = chosen = missed = qualifying = 0
    for episode in episodes:
        for row in episode["rows"]:
            attempts += 1
            success = row["constraints_satisfied"] and row["is_new_molecule"]
            qualifying += success
            options = set()
            if row["reasoning_complete"] and not row["malformed_reasoning_boundary"]:
                thought, _, _ = row["raw_completion"].partition("</think>")
                history = {parse(raw)["canonical_smiles"] for raw in row["history_before"]}
                mentions = {item["canonical_smiles"] for item in extract_smiles_mentions(thought.removeprefix("<think>"))}
                options = {molecule for molecule in mentions - history
                           if api.describe(molecule, row["stage"])["constraints_satisfied"]}
            pick = success and row["canonical_smiles"] in options
            opportunities += bool(options)
            chosen += pick
            missed += bool(options) and not success
            if bonus:
                row["ppo_reward"] = row["reward"] + bonus * pick
    return {"attempts": attempts, "choice_opportunities": opportunities, "chosen_trace_candidates": chosen,
            "unsuccessful_with_opportunity": missed, "qualifying_new_finals": qualifying}


def score_choice_feedback(episodes, tokenizer, *, api, bonus):
    trace = score_trace_feedback(episodes, tokenizer, validity_weight=0.25, diversity_weight=0)
    trace["selection"] = selection_metrics(episodes, api, bonus=bonus)
    return trace
