"""Protocol helpers for the pinned pretrained reasoning benchmark.

This module is deliberately independent of the older forced-reasoning pilots.
It never inserts or forces a reasoning delimiter and scores only the complete
final-answer channel produced after a native ``</think>`` token.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from statistics import mean
from typing import Any

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


ATTEMPTS_PER_EPISODE = 20


@dataclass(frozen=True)
class NativeChannels:
    raw_output: str
    reasoning_text: str | None
    reasoning_complete: bool | None
    final_text: str
    raw_final_output: str
    reasoning_token_ids: list[int] | None
    final_token_ids: list[int]
    completion_token_ids: list[int]


def split_native_channels(
    token_ids: Iterable[int],
    tokenizer: Any,
    *,
    thinking: bool,
    thinking_end_token_id: int | None = None,
) -> NativeChannels:
    """Split generated tokens without searching an incomplete trace for an answer."""
    ids = list(token_ids)
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    if not thinking:
        raw_final = tokenizer.decode(ids, skip_special_tokens=True)
        final = raw_final.strip()
        return NativeChannels(raw, None, None, final, raw_final, None, ids, ids)
    if thinking_end_token_id is None:
        raise ValueError("thinking_end_token_id is required for a thinking checkpoint")
    try:
        boundary = len(ids) - 1 - ids[::-1].index(thinking_end_token_id)
    except ValueError:
        reasoning = tokenizer.decode(ids, skip_special_tokens=True)
        return NativeChannels(raw, reasoning, False, "", "", ids, [], ids)
    reasoning_ids = ids[:boundary]
    final_ids = ids[boundary + 1 :]
    reasoning = tokenizer.decode(reasoning_ids, skip_special_tokens=True)
    raw_final = tokenizer.decode(final_ids, skip_special_tokens=True)
    final = raw_final.strip()
    return NativeChannels(raw, reasoning, True, final, raw_final, reasoning_ids, final_ids, ids)


def strict_score(api: Any, stage: str, final_text: str, history: list[str]) -> dict[str, Any]:
    """Score the entire stripped final body using the canonical curriculum parser."""
    body = final_text.strip()
    row = api.score(body, history, stage)
    scaffold = None
    if row["valid"]:
        mol = Chem.MolFromSmiles(row["canonical_smiles"], sanitize=True)
        scaffold = Chem.MolToSmiles(
            MurckoScaffold.GetScaffoldForMol(mol), canonical=True, isomericSmiles=True
        )
    row["final_body"] = body
    row["scaffold_smiles"] = scaffold
    row["qualifying_scaffold"] = scaffold if row["constraints_satisfied"] and scaffold else None
    return row


def stable_attempt_id(
    run_id: str, model_key: str, task_id: str, episode: int, attempt: int
) -> str:
    material = f"{run_id}\0{model_key}\0{task_id}\0{episode}\0{attempt}".encode()
    return sha256(material).hexdigest()[:24]


def episode_seed(base_seed: int, task_index: int, episode: int, attempt: int) -> int:
    if not 0 <= task_index < 100 or not 1 <= episode <= 99 or not 1 <= attempt <= 99:
        raise ValueError("seed coordinates outside the frozen schedule")
    # CanonicalTaskAPI.evaluation_spec assigns 10,000 * (task_index + 1).
    # Repeated episodes share one batched RNG seed at each attempt position.
    return base_seed + 10_000 * (task_index + 1) + attempt - 1


def summarize_episode(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != ATTEMPTS_PER_EPISODE:
        raise ValueError("an episode must contain exactly 20 attempts")
    if [row["attempt"] for row in rows] != list(range(1, ATTEMPTS_PER_EPISODE + 1)):
        raise ValueError("attempts must be ordered 1..20")
    valid = [row for row in rows if row["valid"]]
    qualifying = [row for row in valid if row["constraints_satisfied"]]
    canonical = {row["canonical_smiles"] for row in qualifying}
    valid_canonical = {row["canonical_smiles"] for row in valid}
    valid_literals = {row["final_body"] for row in valid}
    scaffolds = {row["qualifying_scaffold"] for row in qualifying if row["qualifying_scaffold"]}
    completed_reasoning = [row for row in rows if row["reasoning_complete"] is True]
    visible_reasoning = [row for row in rows if row["reasoning_complete"] is not None]
    output_counts = [row["completion_token_count"] for row in rows]
    wall_seconds = sum(float(row["latency_seconds"]) for row in rows)
    return {
        "model": rows[0]["model"],
        "model_key": rows[0]["model_key"],
        "task_id": rows[0]["task_id"],
        "split": rows[0]["split"],
        "episode": rows[0]["episode"],
        "attempts": len(rows),
        "valid_count": len(valid),
        "validity_rate": len(valid) / len(rows),
        "qualifying_count": len(qualifying),
        "qualification_all_attempts": len(qualifying) / len(rows),
        "qualification_valid_attempts": len(qualifying) / len(valid) if valid else None,
        "unique_valid_molecules": len(valid_canonical),
        "unique_valid_literal_smiles": len(valid_literals),
        "distinct_qualifying_canonical_molecules": len(canonical),
        "task_reward_total": sum(float(row["task_reward"]) for row in rows),
        "task_reward_mean": mean(float(row["task_reward"]) for row in rows),
        "distinct_nonempty_qualifying_scaffolds": len(scaffolds),
        "acyclic_qualifying_count": sum(row["scaffold_smiles"] == "" for row in qualifying),
        "reasoning_channel_available": bool(visible_reasoning),
        "reasoning_complete_count": len(completed_reasoning) if visible_reasoning else None,
        "missing_reasoning_end_count": (
            sum(row["reasoning_complete"] is False for row in rows) if visible_reasoning else None
        ),
        "thoughts_without_final_answer_count": (
            sum(row["reasoning_complete"] is not True or not row["final_text"].strip() for row in rows)
            if visible_reasoning else None
        ),
        "thoughts_without_final_answer_rate": (
            sum(row["reasoning_complete"] is not True or not row["final_text"].strip() for row in rows)
            / len(rows) if visible_reasoning else None
        ),
        "completion_tokens_total": sum(output_counts),
        "completion_tokens_mean": mean(output_counts),
        "wall_seconds": wall_seconds,
        "completion_truncated_count": sum(bool(row["completion_truncated"]) for row in rows),
    }


def validate_complete_records(rows: list[dict[str, Any]], *, episodes_per_task: int) -> None:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    ids: set[str] = set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError(f"duplicate stable id: {row['id']}")
        ids.add(row["id"])
        groups.setdefault((row["model_key"], row["task_id"], row["episode"]), []).append(row)
    for key, group in groups.items():
        if len(group) != ATTEMPTS_PER_EPISODE or {r["attempt"] for r in group} != set(range(1, 21)):
            raise ValueError(f"incomplete episode: {key}")
    expected_episodes: dict[tuple[str, str], set[int]] = {}
    for model, task, episode in groups:
        expected_episodes.setdefault((model, task), set()).add(episode)
    expected = set(range(1, episodes_per_task + 1))
    for key, episodes in expected_episodes.items():
        if episodes != expected:
            raise ValueError(f"wrong episode set for {key}: {sorted(episodes)}")
