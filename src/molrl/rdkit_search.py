"""Matched chain and tree search using complete SMILES actions."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from math import isqrt, log, sqrt
from pathlib import Path
from time import perf_counter

from molrl.canonical_curriculum import parse
from molrl.generation import Generator, TransformersQwenGenerator
from molrl.model_cache import THINKING_MODEL, THINKING_REVISION
from molrl.tasks import MoleculeTask, load_tasks


def feedback(task: MoleculeTask, smiles: str) -> dict:
    molecule = parse(smiles)
    if not molecule["valid"]:
        return {"smiles": None, "valid": False, "checks": {}}
    descriptors = molecule["descriptors"]
    return {
        "smiles": molecule["canonical_smiles"],
        "valid": True,
        "checks": {
            c.property: {
                "value": descriptors[c.property],
                "status": "below" if descriptors[c.property] < c.minimum
                else "above" if descriptors[c.property] > c.maximum else "pass",
            }
            for c in task.constraints
        },
    }


def qualifies(scored: dict) -> bool:
    return scored["valid"] and all(check["status"] == "pass" for check in scored["checks"].values())


def descriptor_reward(task: MoleculeTask, scored: dict) -> float:
    """Exact hits score one. Valid misses give a signal for approaching the window."""
    if not scored["valid"]:
        return 0.0
    if qualifies(scored):
        return 1.0
    distances = []
    for constraint in task.constraints:
        value = scored["checks"][constraint.property]["value"]
        distance = max(constraint.minimum - value, value - constraint.maximum, 0.0)
        distances.append(distance / (constraint.maximum - constraint.minimum or 1.0))
    return 0.8 / (1.0 + sum(distances))


def submitted_smiles(answer: str) -> str:
    """Accept only one answer, optionally enclosed in conventional formatting."""
    answer = answer.strip()
    fenced = re.fullmatch(r"```(?:smiles)?[ \t]*\r?\n([^\r\n]+)\r?\n```", answer, re.IGNORECASE)
    if fenced:
        answer = fenced[1].strip()
    if "\n" in answer or "\r" in answer:
        return ""
    answer = re.sub(r"^\*\*SMILES:\*\*\s*|^SMILES:\s*", "", answer, flags=re.IGNORECASE)
    if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in "`'\"":
        answer = answer[1:-1].strip()
    return answer


@dataclass
class Node:
    history: tuple[dict, ...]
    path: tuple[int, ...] = ()
    children: dict[str | None, Node] = field(default_factory=dict)
    visits: int = 0
    return_sum: int = 0
    expansion_draws: int = 0

    def ucb(self, parent_visits: int) -> float:
        return self.return_sum / self.visits + sqrt(2 * log(parent_visits) / self.visits)


def run_episode(
    generator: Generator,
    task: MoleculeTask,
    *,
    arm: str,
    episode_seed: int,
    cap: int = 32,
    starting_smiles: str | None = None,
    widening: str = "draws",
    on_event: Callable[[dict], None] = lambda event: None,
) -> dict:
    if arm not in {"chain", "mcts", "greedy"} or cap < 1:
        raise ValueError("Require arm chain, mcts or greedy and a positive proposal cap")
    if widening not in {"draws", "distinct"}:
        raise ValueError("Widening must count expansion draws or distinct children")
    if not task.constraints:
        raise ValueError("Search requires at least one property constraint")
    root = Node(())
    if starting_smiles is not None:
        initial = feedback(task, starting_smiles)
        if not initial["valid"] or qualifies(initial):
            raise ValueError("An explicit starting molecule must be valid and miss the target")
        root = Node((initial,))
    started = perf_counter()
    rows: list[dict] = []
    seen: set[str] = set()
    backups = 0
    best_reward = 0.0

    def priority(child: Node, parent: Node) -> float:
        if arm == "greedy":
            return descriptor_reward(task, child.history[-1])
        return child.ucb(parent.visits)

    def propose(parent: Node, phase: str) -> Node:
        nonlocal hit, best_reward
        prompt = (
            task.prompt()
            + "\nPrefer small, ordinary organic structures. Use RDKit feedback to revise prior ideas "
            "or try another structure. Avoid previously proposed molecules on this branch."
            + "\nBranch feedback, oldest first, including any supplied starting molecule: "
            + json.dumps(parent.history, separators=(",", ":"))
        )
        attempt = len(rows) + 1
        # Corresponding calls use common scheduled seeds; only identical prompts
        # are expected to produce identical samples across arms.
        seed = episode_seed + attempt - 1
        response = generator.generate(prompt, task_id=task.id, attempt=attempt, seed=seed)
        submitted = (
            submitted_smiles(response.text_for_scoring)
            if not response.generation_error and not response.truncated
            and response.reasoning_complete is not False else ""
        )
        scored = feedback(task, submitted)
        hit = qualifies(scored)
        smiles = scored["smiles"]
        reward = descriptor_reward(task, scored)
        best_reward = max(best_reward, reward)
        row = {
            "event": "proposal",
            "arm": arm,
            "episode_seed": episode_seed,
            "attempt": attempt,
            "seed": seed,
            "phase": phase,
            "parent_path": parent.path,
            "prompt": prompt,
            "submitted_smiles": submitted,
            **asdict(response),
            **scored,
            "hit": hit,
            "descriptor_reward": reward,
            "repeat": smiles in seen,
        }
        rows.append(row)
        on_event(row)
        if smiles is not None:
            seen.add(smiles)
        return Node((*parent.history, scored), (*parent.path, attempt))

    hit = False
    chain_tip = root
    while not hit and len(rows) < cap:
        if arm == "chain":
            chain_tip = propose(chain_tip, "chain")
            continue

        # Widen gradually. Counting draws lets UCT descend when repeated
        # canonical actions prevent this node from adding distinct children.
        path = [root]
        while True:
            parent = path[-1]
            width = parent.expansion_draws if widening == "draws" else len(parent.children)
            if width < 2 + isqrt(parent.visits):
                break
            path.append(max(parent.children.values(), key=lambda child: priority(child, parent)))
        first_attempt = len(rows) + 1
        expanded = propose(parent, "expansion")
        parent.expansion_draws += 1
        child_key = expanded.history[-1]["smiles"]
        child = parent.children.setdefault(child_key, expanded)
        path.append(child)
        if not hit and len(rows) < cap:
            propose(child, "rollout")

        # G is one iff this simulation found a hit; Q is the mean G over visits.
        for node in path:
            node.visits += 1
            node.return_sum += int(hit)
        backups += 1
        on_event({
            "event": "backup",
            "arm": arm,
            "episode_seed": episode_seed,
            "proposal_range": (first_attempt, len(rows)),
            "return": int(hit),
            "updates": [
                {"path": node.path, "visits": node.visits, "return_sum": node.return_sum}
                for node in path
            ],
        })

    return {
        "arm": arm,
        "episode_seed": episode_seed,
        "hit": hit,
        "hit_at": len(rows) if hit else None,
        "hit_smiles": rows[-1]["smiles"] if hit else None,
        "best_descriptor_reward": best_reward,
        "attempts": len(rows),
        "valid": sum(row["valid"] for row in rows),
        "unique_valid": len(seen),
        "repeats": sum(row["repeat"] for row in rows),
        "truncated": sum(row["truncated"] is True for row in rows),
        "generation_errors": sum(row["generation_error"] is not None for row in rows),
        "output_tokens": sum(row["output_tokens"] or 0 for row in rows),
        "input_tokens": sum(row["input_tokens"] or 0 for row in rows),
        "backups": backups,
        "below_root_expansions": sum(row["phase"] == "expansion" and bool(row["parent_path"]) for row in rows),
        "max_proposal_depth": max(len(row["parent_path"]) + 1 for row in rows),
        "seconds": round(perf_counter() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--start-smiles")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=81119000)
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument("--widening", choices=("draws", "distinct"), default="draws")
    parser.add_argument("--model", default=THINKING_MODEL)
    parser.add_argument("--revision", default=THINKING_REVISION)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.pairs, args.cap, args.max_new_tokens, args.cpu_threads) < 1:
        parser.error("Pairs, proposal cap, token cap and CPU threads must be positive")
    _, tasks = load_tasks(args.tasks)
    task = next((task for task in tasks if task.id == args.task), None)
    if task is None:
        parser.error(f"Unknown task {args.task}")
    if args.output.exists():
        parser.error("Output directory already exists")

    import torch
    import transformers
    from rdkit import rdBase

    torch.set_num_threads(args.cpu_threads)
    generator = TransformersQwenGenerator(
        args.model, revision=args.revision, checkpoint_path=args.checkpoint,
        device=args.device, thinking=args.thinking, max_new_tokens=args.max_new_tokens,
        temperature=1.0, top_p=1.0, local_files_only=True,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "task": asdict(task),
        "tasks_sha256": sha256(args.tasks.read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "starting_smiles": args.start_smiles,
        "proposals_per_arm": args.cap,
        "completion_tokens_per_proposal": args.max_new_tokens,
        "max_completion_tokens_per_arm": args.cap * args.max_new_tokens,
        "answer_parser": "one SMILES with optional label, quotes, or enclosing code fence",
        "mcts_widening": args.widening,
        "pairs": args.pairs,
        "base_seed": args.seed,
        "model": generator.model_name,
        "generation": generator.settings,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "rdkit": rdBase.rdkitVersion,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    with (args.output / "trace.jsonl").open("x", buffering=1) as trace:
        def write_event(event: dict) -> None:
            trace.write(json.dumps(event, allow_nan=False) + "\n")

        for pair in range(args.pairs):
            # Alternate arm order and keep nonoverlapping seed ranges.
            arms = ("chain", "mcts") if pair % 2 == 0 else ("mcts", "chain")
            for arm in arms:
                summary = run_episode(
                    generator, task, arm=arm, cap=args.cap, starting_smiles=args.start_smiles,
                    episode_seed=args.seed + pair * args.cap, widening=args.widening, on_event=write_event,
                )
                results.append(summary)
                write_event({"event": "summary", **summary})
                print(json.dumps(summary), flush=True)
                if summary["generation_errors"] == summary["attempts"]:
                    raise RuntimeError("Every generation failed; inspect the run trace")
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
