"""Chemical-space diversity of intermediate candidates in visible reasoning traces.

The final submitted molecule and molecules already present in an attempt's
episode history are excluded. This makes the metric a process measure rather
than a re-encoding of the final outcome.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import argparse
import json
import math
import random
import re

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator


QUOTED = re.compile(r"(?P<quote>[`\"'])(?P<body>[^`\"'\n]{1,120})(?P=quote)")
BARE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:Cl|Br|[BCNOPSFIbcnops]|\[[^\]\s]{1,30}\])"
    r"(?:Cl|Br|[BCNOPSFIbcnops0-9@+\-\[\]()=#$\\/%\.])*"
    r"(?![A-Za-z0-9])"
)
ATOM = re.compile(r"Cl|Br|[BCNOPSFIbcnops]|\[[^\]]+\]")
SMILES_PUNCTUATION = set("[]=#()@+\\/")
CARBON_ATOM = re.compile(r"(?:[Cc]|\[\d*[Cc](?![a-z]).*\])$")
PARTIAL_SUFFIX = re.compile(r"[\])]+[A-Za-z0-9]")
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)


def canonicalize_smiles(text: str) -> tuple[str, Chem.Mol] | None:
    value = text.strip().strip(".,;:!?*")
    if not value or any(character.isspace() for character in value):
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(value, sanitize=True)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return canonical, mol


def _smiles_spans(text: str):
    spans: list[tuple[int, int, str, str]] = []
    quoted_spans = []
    for match in QUOTED.finditer(text):
        if not BARE.fullmatch(match.group("body").strip().rstrip(".,;:!?")):
            continue
        quoted_spans.append((match.start(), match.end()))
        spans.append((match.start("body"), match.end("body"), match.group("body"), "quoted"))
    for match in BARE.finditer(text):
        if any(start <= match.start() and match.end() <= end for start, end in quoted_spans):
            continue
        value = match.group(0)
        atom_count = len(ATOM.findall(value))
        if atom_count < 2 and not any(character in SMILES_PUNCTUATION for character in value):
            continue
        spans.append((match.start(), match.end(), value, "bare"))
    seen_spans = set()
    for start, end, raw, source in sorted(spans):
        if (start, end) in seen_spans:
            continue
        seen_spans.add((start, end))
        if source == "bare" and raw.rstrip(".") == "II" and text[max(0, start - 7):start].lower() in ("switch-", "switch "):
            continue
        yield start, end, raw, source


def extract_smiles_mentions(text: str | None) -> list[dict]:
    """Extract ordered, RDKit-valid mentions, including explicitly quoted atoms."""
    mentions = []
    for start, end, raw, source in _smiles_spans(text or ""):
        parsed = canonicalize_smiles(raw)
        if parsed is None:
            continue
        canonical, _ = parsed
        mentions.append({
            "raw": raw.strip(),
            "canonical_smiles": canonical,
            "start": start + len(raw) - len(raw.lstrip()),
            "end": end - (len(raw) - len(raw.rstrip())),
            "source": source,
        })
    return mentions


def extract_smiles_attempts(text: str) -> list[dict]:
    """Find plausible organic SMILES spans before checking whether they parse."""
    attempts = []
    for start, end, raw, _ in _smiles_spans(text):
        stripped = raw.lstrip()
        value = stripped.rstrip().rstrip(".,;:!?")
        if not BARE.fullmatch(value) or PARTIAL_SUFFIX.match(text, end):
            continue
        atoms = ATOM.findall(value)
        # Short prose tokens, formulae, and isolated functional-group fragments
        # collide with SMILES much more often than recognizable organic strings.
        if len(atoms) < 3 or not any(CARBON_ATOM.fullmatch(atom) for atom in atoms):
            continue
        if "-" in value and not any(char.isdigit() or char in SMILES_PUNCTUATION for char in value):
            continue
        start += len(raw) - len(stripped)
        attempts.append(dict(raw=value, start=start, end=start + len(value)))
    return attempts


def intermediate_candidates(rows: list[dict]) -> list[dict]:
    """Extract candidates after removing prior history and final answers."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"], row["task_id"], str(row["episode"])].append(row)
    results = []
    for _, group in sorted(grouped.items()):
        history: set[str] = set()
        for row in sorted(group, key=lambda item: item["attempt"]):
            mentions = extract_smiles_mentions(row.get("reasoning_text"))
            final = row.get("canonical_smiles")
            kept = []
            seen = set()
            excluded_history = []
            excluded_final = []
            for mention in mentions:
                canonical = mention["canonical_smiles"]
                if canonical in history:
                    excluded_history.append(mention)
                elif final and canonical == final:
                    excluded_final.append(mention)
                elif canonical not in seen:
                    kept.append(mention)
                    seen.add(canonical)
            results.append({
                "id": row["id"],
                "model": row["model"],
                "task_id": row["task_id"],
                "episode": row["episode"],
                "attempt": row["attempt"],
                "all_valid_mentions": len(mentions),
                "excluded_history_mentions": len(excluded_history),
                "excluded_final_mentions": len(excluded_final),
                "candidate_count": len(kept),
                "candidates": kept,
                "history_canonical_smiles": sorted(history),
                "final_canonical_smiles": final,
            })
            if final:
                history.add(final)
    return results


def fingerprints(candidates: list[dict], cap: int) -> list:
    selected = candidates[:cap] if cap else candidates
    result = []
    for candidate in selected:
        parsed = canonicalize_smiles(candidate["canonical_smiles"])
        if parsed is None:
            raise RuntimeError("Saved canonical candidate failed to parse")
        result.append(FINGERPRINT.GetFingerprint(parsed[1]))
    return result


def candidate_set_distance(a: list, b: list) -> float | None:
    """Symmetric mean nearest-neighbor Tanimoto distance."""
    if not a or not b:
        return None
    a_to_b = [1.0 - max(DataStructs.BulkTanimotoSimilarity(item, b)) for item in a]
    b_to_a = [1.0 - max(DataStructs.BulkTanimotoSimilarity(item, a)) for item in b]
    return (mean(a_to_b) + mean(b_to_a)) / 2.0


def molecule_set_jaccard_similarity(a: list[str], b: list[str]) -> float | None:
    """Molecular Jaccard similarity over canonical-molecule identity sets."""
    left, right = set(a), set(b)
    if not left or not right:
        return None
    return len(left & right) / len(left | right)


def molecule_distance(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    parsed_a, parsed_b = canonicalize_smiles(a), canonicalize_smiles(b)
    if parsed_a is None or parsed_b is None:
        return None
    fp_a = FINGERPRINT.GetFingerprint(parsed_a[1])
    fp_b = FINGERPRINT.GetFingerprint(parsed_b[1])
    return 1.0 - DataStructs.TanimotoSimilarity(fp_a, fp_b)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + end - 1) / 2 + 1
        for ordered_index in order[index:end]:
            ranks[ordered_index] = rank
        index = end
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = mean(rx), mean(ry)
    numerator = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    dx = sum((x - mx) ** 2 for x in rx)
    dy = sum((y - my) ** 2 for y in ry)
    return numerator / math.sqrt(dx * dy) if dx and dy else None


def _distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "minimum": None, "median": None, "mean": None, "maximum": None}
    return {
        "count": len(ordered),
        "minimum": ordered[0],
        "median": median(ordered),
        "mean": mean(ordered),
        "maximum": ordered[-1],
    }


def analyze(rows: list[dict], cap: int = 10) -> dict:
    if cap < 1:
        raise ValueError("cap must be positive")
    traces = intermediate_candidates(rows)
    trace_lookup = {trace["id"]: trace for trace in traces}
    row_lookup = {row["id"]: row for row in rows}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"], row["task_id"], str(row["episode"])].append(row)
    pair_records = []
    for (model, task, episode), group in sorted(grouped.items()):
        group = sorted(group, key=lambda item: item["attempt"])
        if len(group) != 20:
            raise ValueError("Require complete 20-attempt episodes")
        cached = {
            row["id"]: fingerprints(trace_lookup[row["id"]]["candidates"], cap)
            for row in group
        }
        canonical_all = {
            row["id"]: [candidate["canonical_smiles"]
                        for candidate in trace_lookup[row["id"]]["candidates"]]
            for row in group
        }
        for a, b in combinations(group, 2):
            trace_distance = candidate_set_distance(cached[a["id"]], cached[b["id"]])
            capped_jaccard = molecule_set_jaccard_similarity(
                canonical_all[a["id"]][:cap], canonical_all[b["id"]][:cap]
            )
            all_jaccard = molecule_set_jaccard_similarity(
                canonical_all[a["id"]], canonical_all[b["id"]]
            )
            final_distance = molecule_distance(a.get("canonical_smiles"), b.get("canonical_smiles"))
            pair_records.append({
                "model": model,
                "task_id": task,
                "episode": episode,
                "a_id": a["id"],
                "b_id": b["id"],
                "a_attempt": a["attempt"],
                "b_attempt": b["attempt"],
                "attempt_gap": b["attempt"] - a["attempt"],
                "a_candidate_count": min(cap, trace_lookup[a["id"]]["candidate_count"]),
                "b_candidate_count": min(cap, trace_lookup[b["id"]]["candidate_count"]),
                "trace_candidate_set_distance": trace_distance,
                "capped_candidate_exact_jaccard_similarity": capped_jaccard,
                "all_candidate_exact_jaccard_similarity": all_jaccard,
                "all_candidate_exact_jaccard_distance": (
                    1.0 - all_jaccard if all_jaccard is not None else None
                ),
                "final_molecule_tanimoto_distance": final_distance,
                "both_qualifying": bool(a.get("constraints_satisfied") and b.get("constraints_satisfied")),
            })
    summaries = []
    for (model, task, episode), group in sorted(grouped.items()):
        group_ids = {row["id"] for row in group}
        task_traces = [trace_lookup[row_id] for row_id in group_ids]
        task_pairs = [pair for pair in pair_records if pair["a_id"] in group_ids]
        eligible = [pair for pair in task_pairs if pair["trace_candidate_set_distance"] is not None]
        jaccard_eligible = [pair for pair in task_pairs
                            if pair["all_candidate_exact_jaccard_similarity"] is not None]
        joint = [pair for pair in eligible if pair["final_molecule_tanimoto_distance"] is not None]
        qualifying = [pair for pair in joint if pair["both_qualifying"]]
        jaccard_joint = [pair for pair in jaccard_eligible
                          if pair["final_molecule_tanimoto_distance"] is not None]
        jaccard_qualifying = [pair for pair in jaccard_joint if pair["both_qualifying"]]
        summaries.append({
            "model": model,
            "task_id": task,
            "episode": episode,
            "attempts": len(group),
            "candidate_cap_per_trace": cap,
            "traces_with_candidates": sum(bool(trace["candidate_count"]) for trace in task_traces),
            "candidate_count_before_cap": _distribution([
                trace["candidate_count"] for trace in task_traces
            ]),
            "potential_trace_pairs": len(task_pairs),
            "eligible_trace_pairs": len(eligible),
            "trace_candidate_set_distance": _distribution([
                pair["trace_candidate_set_distance"] for pair in eligible
            ]),
            "capped_candidate_exact_jaccard_similarity": _distribution([
                pair["capped_candidate_exact_jaccard_similarity"] for pair in task_pairs
                if pair["capped_candidate_exact_jaccard_similarity"] is not None
            ]),
            "all_candidate_exact_jaccard_similarity": _distribution([
                pair["all_candidate_exact_jaccard_similarity"] for pair in jaccard_eligible
            ]),
            "valid_final_pairs": len(joint),
            "qualifying_final_pairs": len(qualifying),
            "valid_final_molecule_distance": _distribution([
                pair["final_molecule_tanimoto_distance"] for pair in joint
            ]),
            "qualifying_final_molecule_distance": _distribution([
                pair["final_molecule_tanimoto_distance"] for pair in qualifying
            ]),
            "spearman_trace_vs_valid_final_distance": spearman(
                [pair["trace_candidate_set_distance"] for pair in joint],
                [pair["final_molecule_tanimoto_distance"] for pair in joint],
            ),
            "spearman_trace_vs_qualifying_final_distance": spearman(
                [pair["trace_candidate_set_distance"] for pair in qualifying],
                [pair["final_molecule_tanimoto_distance"] for pair in qualifying],
            ),
            "spearman_all_candidate_jaccard_distance_vs_valid_final_distance": spearman(
                [pair["all_candidate_exact_jaccard_distance"] for pair in jaccard_joint],
                [pair["final_molecule_tanimoto_distance"] for pair in jaccard_joint],
            ),
            "spearman_all_candidate_jaccard_distance_vs_qualifying_final_distance": spearman(
                [pair["all_candidate_exact_jaccard_distance"] for pair in jaccard_qualifying],
                [pair["final_molecule_tanimoto_distance"] for pair in jaccard_qualifying],
            ),
            "spearman_trace_distance_vs_attempt_gap": spearman(
                [pair["trace_candidate_set_distance"] for pair in eligible],
                [pair["attempt_gap"] for pair in eligible],
            ),
        })
    return {
        "method": {
            "name": "TraceExplore@20 candidate-set chemical distance",
            "extractor": "conservative regex plus RDKit parse/sanitize; quoted and SMILES-like bare strings",
            "history_filter": "canonical molecules from earlier episode attempts removed",
            "final_filter": "the current attempt's final canonical molecule removed wherever mentioned",
            "candidate_cap_per_trace": cap,
            "fingerprint": "Morgan radius=2, fpSize=2048, includeChirality=true",
            "pair_distance": "symmetric mean nearest-neighbor (Chamfer-style) Tanimoto distance",
            "primary_similarity_label": "Molecular Jaccard similarity",
            "primary_diversity_label": "Molecular Jaccard distance (1 - Molecular Jaccard similarity)",
            "exact_set_similarity": "Molecular Jaccard similarity: exact set Jaccard of canonical intermediate-molecule identities; all-candidate and capped variants reported",
            "limitations": [
                "Only explicit SMILES are extracted; molecule names without SMILES are missed.",
                "A valid SMILES mentioned as a generic example may be counted as exploration.",
                "Pairwise correlations are descriptive because the 190 pairs overlap.",
            ],
        },
        "summary": summaries,
        "traces": traces,
        "pairs": pair_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-cap", type=int, default=10)
    args = parser.parse_args()
    started = perf_counter()
    rows = [json.loads(line) for line in args.attempts.read_text().splitlines() if line.strip()]
    result = analyze(rows, cap=args.candidate_cap)
    elapsed = perf_counter() - started
    result["runtime"] = {
        "wall_seconds": elapsed,
        "attempts": len(rows),
        "pairs": len(result["pairs"]),
        "hardware": "local CPU",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = result.pop("pairs")
    traces = result.pop("traces")
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    (args.output / "trace_candidates.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in traces)
    )
    (args.output / "pairs.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in pairs)
    )
    print(json.dumps(result["runtime"], sort_keys=True))


if __name__ == "__main__":
    main()
