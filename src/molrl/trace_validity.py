"""Score SMILES in reasoning and locate their sampled thinking actions."""

from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
from math import isfinite
from statistics import mean
import re

from molrl.canonical_curriculum import parse


CANDIDATE_LINE = re.compile(r"^[^\S\n]*Candidate:[^\S\n]*(?P<payload>[^\n]*)$", re.MULTILINE | re.IGNORECASE)
TAG_PROMPTS = {
    "direct": (
        "Inside your thinking, put each molecule you propose on its own line starting with Candidate: "
        "followed immediately by the SMILES. You may continue thinking on later lines. "
        "After thinking, return just one SMILES with no label.\n"
    ),
    "example": (
        "Use a candidate list inside your thinking. Each candidate line has the exact form below:\n"
        "Candidate: CCO\n"
        "This line only illustrates the format. Write candidate lines for the molecules you consider. "
        "After thinking, return your final answer as just one SMILES with no label.\n"
    ),
    "prefilled_tag": (
        "Begin your thinking by filling in a candidate line with only a SMILES, then a newline. "
        "You can write more Candidate: lines for other possibilities. After thinking, return one SMILES with no label.\n"
    ),
    "delayed_tag": (
        "In your thinking, when you reach a line starting with Candidate:, continue the line with only a SMILES. "
        "Use your reasoning to choose the final answer. After thinking, return one SMILES with no label.\n"
    ),
}
THINKING_PREFILL = "<think>\nCandidate:"
DELAYED_TAG_AT = 400


def sampled_trace(row, tokenizer):
    tokens = row["response_token_ids"][:row["reasoning_tokens"]]

    @lru_cache(maxsize=None)
    def decoded(end):
        return tokenizer.decode(tokens[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    text = decoded(len(tokens))
    prefill = row.get("thinking_prefill", "")
    forced = set(row.get("forced_token_positions", ()))

    def length(end):
        return len(decoded(end))

    def positions(start, end, *, punctuation=""):
        start -= len(prefill)
        end -= len(prefill)
        if not 0 <= start < end <= len(text):
            return []
        left = bisect_right(range(len(tokens) + 1), start, key=length) - 1
        right = bisect_left(range(len(tokens) + 1), end, key=length)
        # Prefix decodes check boundaries even next to incomplete UTF-8 tokens.
        before, after = decoded(left), decoded(right)
        outside = text[len(before):start] + text[end:len(after)]
        if (left < right <= len(tokens) and len(before) <= start < end <= len(after)
                and text.startswith(before) and text.startswith(after)
                and all(char.isspace() or char in punctuation for char in outside)):
            return [position for position in range(left, right) if position not in forced]
        return []

    return prefill + text, positions


def trace_candidates(row, tokenizer):
    if not row["reasoning_complete"] or row["malformed_reasoning_boundary"]:
        return []
    text, positions = sampled_trace(row, tokenizer)
    slots = []
    for match in CANDIDATE_LINE.finditer(text):
        raw = match["payload"].rstrip()
        parsed = parse(raw)
        start = match.start("payload")
        indices = positions(start, start + len(raw))
        slots.append({"raw": raw, "canonical_smiles": parsed["canonical_smiles"], "positions": indices})
    return slots


def trace_metrics(episodes, tokenizer, api):
    count = Counter()
    molecules = Counter()
    distances = []
    for episode in episodes:
        earlier = []
        for row in episode["rows"]:
            slots = trace_candidates(row, tokenizer)
            candidates = set(eligible_candidates(row, slots))
            pairs = molecular_distances(candidates, earlier)
            earlier.append(candidates)
            count["comparable_trace_pairs"] += len(pairs)
            if pairs:
                distances.append(mean(pairs))
            count["attempts"] += 1
            count["delayed_tags_inserted"] += row.get("thinking_tag_inserted", False)
            count["traces_with_tags"] += bool(slots)
            count["traces_with_aligned_candidates"] += any(slot["positions"] for slot in slots)
            count["plain_final_answers"] += bool(row["raw_output"].strip()) and not any(
                c.isspace() for c in row["raw_output"].strip()
            )
            count["valid_final_answers"] += row["valid"]
            seen = set()
            for slot in slots:
                canonical = slot["canonical_smiles"]
                count["tags"] += 1
                count["nonempty_tags"] += bool(slot["raw"])
                count["aligned_tags"] += bool(slot["positions"])
                if canonical is not None:
                    count["valid_tags"] += 1
                    count["repeated_candidates_within_trace"] += canonical in seen
                    count["candidates_matching_final_answer"] += canonical == row["canonical_smiles"]
                    count["qualifying_candidates"] += api.describe(slot["raw"], row["stage"])["constraints_satisfied"]
                    seen.add(canonical)
                    molecules[canonical] += 1
    count["different_candidates"] = len(molecules)
    return {**count, "most_frequent_candidates": [list(item) for item in molecules.most_common(5)],
            "mean_trace_distance": mean(distances) if distances else None}


def eligible_candidates(row, slots, *, require_positions=True):
    excluded = {parse(raw)["canonical_smiles"] for raw in row["history_before"]}
    excluded.update((None, row["canonical_smiles"]))
    candidates = {}
    for slot in slots:
        canonical = slot["canonical_smiles"]
        if canonical not in excluded and (slot["positions"] or not require_positions):
            if not candidates.get(canonical):
                candidates[canonical] = slot["positions"]
    return candidates


def molecular_distances(current, earlier):
    return [1 - len(current & prior) / len(current | prior) for prior in earlier if current and prior]


def whole_trace_candidates(row, tokenizer):
    """Extract valid mentions across the trace, keeping scorable sets and sampled spans."""
    from molrl.trace_candidate_diversity import extract_smiles_mentions

    if not row["reasoning_complete"] or row["malformed_reasoning_boundary"]:
        return {}
    text, positions = sampled_trace(row, tokenizer)
    slots = []
    for mention in extract_smiles_mentions(text):
        slots.append({"canonical_smiles": mention["canonical_smiles"],
                      "positions": positions(mention["start"], mention["end"], punctuation="'\"`.,:;!?()[]{}")})
    return eligible_candidates(row, slots, require_positions=False)


def whole_trace_slots(row, tokenizer):
    """Locate full-trace SMILES attempts, including recognizable invalid strings."""
    from molrl.trace_candidate_diversity import extract_smiles_attempts

    if not row["reasoning_complete"] or row["malformed_reasoning_boundary"]:
        return []
    text, positions = sampled_trace(row, tokenizer)
    candidates = {}
    for mention in extract_smiles_attempts(text):
        raw = mention["raw"]
        canonical = parse(raw)["canonical_smiles"]
        key = canonical, None if canonical else raw
        if key in candidates and candidates[key]["positions"]:
            continue
        indices = positions(mention["start"], mention["end"], punctuation="'\"`.,:;!?()[]{}")
        candidates[key] = {"raw": raw, "canonical_smiles": canonical, "positions": indices}
    return list(candidates.values())


def whole_trace_metrics(episodes, tokenizer):
    per_episode = []
    trace_count = candidates = aligned = pairs = 0
    for episode in episodes:
        earlier = []
        distances = []
        for row in episode["rows"]:
            molecules = whole_trace_candidates(row, tokenizer)
            trace_count += bool(molecules)
            candidates += len(molecules)
            aligned += sum(bool(positions) for positions in molecules.values())
            present = set(molecules)
            distances.extend(molecular_distances(present, earlier))
            earlier.append(present)
        if distances:
            pairs += len(distances)
            per_episode.append(mean(distances))
    return {"similarity": 1 - mean(per_episode) if per_episode else None, "eligible_traces": trace_count,
            "eligible_pairs": pairs, "eligible_molecules": candidates, "aligned_molecules": aligned}


def tagged_proximity(row, slots, api):
    excluded = {parse(raw)["canonical_smiles"] for raw in row["history_before"]}
    excluded.add(None)
    candidates = []
    for slot in slots:
        canonical = slot["canonical_smiles"]
        if canonical in excluded or not slot["positions"]:
            continue
        excluded.add(canonical)
        scored = api.score(slot["raw"], [], row["stage"])
        candidates.append((slot["positions"], scored["constraint_proximity"]))
    return candidates


def trace_proximity_metrics(episodes, tokenizer, api):
    values = []
    with_candidates = 0
    for episode in episodes:
        for row in episode["rows"]:
            candidates = tagged_proximity(row, trace_candidates(row, tokenizer), api)
            with_candidates += bool(candidates)
            values.extend(value for _, value in candidates)
    return {"aligned_novel_candidates": len(values), "traces_with_candidates": with_candidates,
            "qualifying_candidates": sum(value == 1.0 for value in values),
            "mean_constraint_proximity": mean(values) if values else None}


def score_trace_feedback(episodes, tokenizer, *, validity_weight, diversity_weight, validity_scope="tagged", diversity_scope="tagged",
                         proximity_weight=0.0, proximity_sharpness=1.0, task_api=None):
    """Add sampled candidate-action credit while leaving final rewards intact."""
    n_episodes = len(episodes)
    if any(scope not in ("tagged", "whole_trace") for scope in (validity_scope, diversity_scope)):
        raise ValueError(f"Unknown trace scope: validity={validity_scope}, diversity={diversity_scope}")
    if proximity_weight and task_api is None:
        raise ValueError("Candidate proximity requires the current task scorer")
    if not isfinite(proximity_sharpness) or proximity_sharpness <= 0:
        raise ValueError("Candidate proximity sharpness must be positive")
    earlier = [[] for _ in episodes]
    metrics = Counter({"traces": 0, "tagged_traces": 0, "candidate_slots": 0, "valid_slots": 0,
                       "credited_traces": 0, "credited_tokens": 0, "comparable_trace_pairs": 0})
    distances = []
    proximity_values = []
    for attempt in zip(*(episode["rows"] for episode in episodes), strict=True):
        scored = []
        proximity = []
        for index, row in enumerate(attempt):
            if validity_scope == "whole_trace":
                extracted = whole_trace_slots(row, tokenizer)
                slots = [slot for slot in extracted if slot["positions"]]
                metrics["extracted_traces"] += bool(extracted)
                metrics["extracted_candidates"] += len(extracted)
            else:
                slots = trace_candidates(row, tokenizer)
                metrics["tagged_traces"] += bool(slots)
            outcomes = [float(slot["canonical_smiles"] is not None) for slot in slots]
            if diversity_scope == "whole_trace":
                candidates = (eligible_candidates(row, slots) if validity_scope == "whole_trace"
                              else whole_trace_candidates(row, tokenizer))
                metrics["diversity_candidates"] += len(candidates)
                metrics["aligned_diversity_candidates"] += sum(bool(positions) for positions in candidates.values())
            else:
                tagged = slots if validity_scope == "tagged" else trace_candidates(row, tokenizer)
                candidates = eligible_candidates(row, tagged)
            present = set(candidates)
            pairs = molecular_distances(present, earlier[index])
            earlier[index].append(present)
            scored.append((slots, outcomes, candidates, mean(pairs) if pairs else None))
            metrics["traces"] += 1
            metrics["candidate_slots"] += len(slots)
            metrics["valid_slots"] += sum(outcomes)
            metrics["comparable_trace_pairs"] += len(pairs)
            if pairs:
                distances.append(mean(pairs))
            if proximity_weight:
                options = tagged_proximity(row, slots, task_api)
                proximity_values.extend(value for _, value in options)
                proximity.append([(positions, value ** proximity_sharpness) for positions, value in options])
        valid_rates = [mean(outcomes) if outcomes else 0.0 for _, outcomes, _, _ in scored]
        valid_sum = sum(valid_rates)
        diversity_sum = sum(diversity or 0.0 for _, _, _, diversity in scored)
        proximity_rates = [mean(value for _, value in options) if options else None for options in proximity]
        proximity_count = sum(value is not None for value in proximity_rates)
        proximity_sum = sum(value for value in proximity_rates if value is not None)
        for index, (row, (slots, outcomes, candidates, diversity)) in enumerate(zip(attempt, scored, strict=True)):
            credit = Counter()
            if validity_weight and slots:
                baseline = (valid_sum - valid_rates[index]) / (n_episodes - 1)
                for slot, valid in zip(slots, outcomes, strict=True):
                    positions = slot["positions"]
                    if positions:
                        value = validity_weight * (valid - baseline) / (len(slots) * len(positions))
                        for position in positions:
                            credit[position] += value
            if diversity_weight and diversity is not None:
                baseline = (diversity_sum - diversity) / (n_episodes - 1)
                aligned = [positions for positions in candidates.values() if positions]
                if aligned and diversity != baseline:
                    metrics["diversity_credited_traces"] += 1
                    metrics["diversity_credited_tokens"] += len({position for span in aligned for position in span})
                for positions in aligned:
                    value = diversity_weight * (diversity - baseline) / (len(aligned) * len(positions))
                    for position in positions:
                        credit[position] += value
            if proximity_count > 1 and proximity_rates[index] is not None:
                baseline = (proximity_sum - proximity_rates[index]) / (proximity_count - 1)
                options = proximity[index]
                for positions, score in options:
                    value = proximity_weight * (score - baseline) / (len(options) * len(positions))
                    for position in positions:
                        credit[position] += value
                        metrics["proximity_credited_tokens"] += bool(value)
            actions = [[position, value] for position, value in sorted(credit.items()) if value]
            if actions:
                row["trace_action_advantages"] = actions
            else:
                row.pop("trace_action_advantages", None)
            metrics["credited_traces"] += bool(actions)
            metrics["credited_tokens"] += len(actions)
    if proximity_weight:
        metrics["proximity_candidates"] = len(proximity_values)
        metrics["qualifying_proximity_candidates"] = sum(value == 1.0 for value in proximity_values)
        metrics["mean_candidate_proximity"] = mean(proximity_values) if proximity_values else None
    return {**metrics, "mean_validity": metrics["valid_slots"] / max(metrics["candidate_slots"], 1),
            "mean_trace_distance": mean(distances) if distances else None}
