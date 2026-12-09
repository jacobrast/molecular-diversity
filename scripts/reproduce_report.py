"""Recalculate the report's numerical results from the archived experiment outputs."""
import argparse
import csv
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "report" / "data"
EVIDENCE = ROOT / "experiments" / "evidence"
POLICIES = ("pretrained", "task", "direct", "staged")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def episode_key(row):
    return row["policy"], row["task"], row["seed"], int(row["episode"])


def rescore_rdkit(rows):
    from molrl.task_aware_curriculum import TaskAwareAPI

    api = TaskAwareAPI(read_json(DATA / "rdkit-assessment-protocol.json"))
    expected = {episode_key(row): row for row in rows}
    warmup = []
    for line in (EVIDENCE / "rdkit-responses.jsonl").read_text().splitlines():
        episode = json.loads(line)
        seen = set()
        valid = qualifying = 0
        coverage = {}
        check(len(episode["responses"]) == 20, "Incomplete RDKit episode")
        for attempt, response in enumerate(episode["responses"], start=1):
            result = api.describe(response, f"qual_{episode['task']}")
            valid += result["valid"]
            if result["constraints_satisfied"]:
                qualifying += 1
                seen.add(result["canonical_smiles"])
            coverage[f"unique_through_{attempt}"] = len(seen)

        key = episode_key(episode)
        if episode["policy"] == "warmup":
            if episode["task"].startswith("eval_"):
                warmup.append(len(seen))
            continue
        expected_row = expected.pop(key)
        measured = dict(coverage, valid_attempts=valid, qualifying_attempts=qualifying)
        check(all(int(expected_row[k]) == v for k, v in measured.items()), f"RDKit mismatch for {key}")
    check(not expected and len(warmup) == 24, "Incomplete RDKit response archive")
    return mean(warmup)


def rdkit(regrade):
    rows = read_csv(DATA / "rdkit-episode-coverage.csv")
    check(len(rows) == len({episode_key(row) for row in rows}) == 192, "RDKit episode count")
    by_task = defaultdict(list)
    by_policy = defaultdict(list)
    for row in rows:
        by_task[row["policy"], row["task"]].append(row)
        split = "development" if row["task"].startswith("dev_") else "held_out"
        by_policy[row["policy"], split].append(row)
    check(len(by_task) == 24 and all(len(group) == 8 for group in by_task.values()), "RDKit task counts")

    def coverage(group, attempt=20):
        return mean(int(row[f"unique_through_{attempt}"]) for row in group) if attempt else 0.0

    curve = read_csv(DATA / "rdkit-coverage-by-attempt.csv")
    check([int(row["attempt"]) for row in curve] == list(range(21)), "RDKit curve attempts")
    output = {}
    for policy in POLICIES:
        dev, held_out = (by_policy[policy, split] for split in ("development", "held_out"))
        check(len(dev) == len(held_out) == 24, f"RDKit split counts for {policy}")
        means = [coverage(dev), coverage(held_out)]
        check(all(abs(coverage(held_out, i) - float(row[policy])) < 1e-8 for i, row in enumerate(curve)),
              f"RDKit figure values for {policy}")
        qualifiers = sum(int(row["qualifying_attempts"]) for row in held_out)
        unique = sum(int(row["unique_through_20"]) for row in held_out)
        output[policy] = dict(
            development=means[0], held_out=means[1], episodes_per_split=24,
            per_task={task: coverage(group) for (arm, task), group in by_task.items() if arm == policy},
            held_out_attempts=dict(qualifying=qualifiers, distinct_within_episode=unique, repeats=qualifiers - unique),
        )
    if regrade:
        output["warmup"] = {"held_out": rescore_rdkit(rows), "episodes": 24}
    return output


def astra_panel(folder_name, arms):
    folder = EVIDENCE / folder_name
    manifest = read_json(folder / "boltz-manifest.json")
    receipts = sorted(folder.glob("boltz-affinity/*/affinity_*.json"))
    if receipts:
        scores = {path.stem.removeprefix("affinity_"): read_json(path)["affinity_probability_binary"]
                  for path in receipts}
        check(len(scores) == len(receipts) == 66, "Astra High/Ultra affinity receipts")
    else:
        scores = read_json(folder / "boltz-summary.json")["scores"]

    by_smiles = {entry["smiles"]: scores[ligand] for ligand, entry in manifest["identifiers"].items()}
    count = read_json(folder / "protocol.json")["rollouts_per_model"]
    output = {}
    for policy, arm in arms.items():
        searches = manifest["nominations"][arm]
        check(count == 16 and set(map(int, searches)) <= set(range(1, count + 1)),
              f"Astra search indices for {arm}")
        search_best = [max((by_smiles[smiles] for smiles in searches.get(str(i), [])), default=0.0)
                       for i in range(1, count + 1)]
        ranked = sorted({smiles for nominees in searches.values() for smiles in nominees},
                        key=by_smiles.__getitem__, reverse=True)
        output[policy] = dict(
            scores=[by_smiles[smiles] for smiles in ranked], searches=count,
            hits_050=sum(score >= 0.50 for score in search_best),
            hits_090=sum(score >= 0.90 for score in search_best),
        )
    return output, scores["mrtx1133"]


def kras():
    archive = read_json(DATA / "kras-ranked-scores.json")
    baselines = archive["additional_per_search"]
    qwen = {
        "pretrained": archive["matched"]["pretrained"],
        "task": baselines["curriculum-task-only"],
        "direct": baselines["curriculum-direct-novelty"],
        "staged": baselines["curriculum-staged-novelty"],
        "petra": archive["matched"]["update-4"],
    }
    # The Qwen archive preserves ranked nominee scores and the 0.50 search-level
    # tally. The largest Qwen score is below 0.90, which determines that tally.
    panels = {}
    for policy, panel in qwen.items():
        metrics = panel["metrics"]
        scores = panel["scores"]
        check(len(scores) == metrics["distinct_screened"] and max(scores) < 0.90, f"Qwen panel for {policy}")
        panels[policy] = dict(
            scores=scores, searches=metrics["rollouts"], hits_050=metrics["boltz_hit_rollouts"], hits_090=0,
            proposals=metrics["proposals"], docked=metrics["scored_proposals"],
            distinct_dock_hits=metrics["distinct_fast_hit_molecules"], scaffolds=metrics["distinct_fast_hit_scaffolds"],
            searches_nominated=metrics["nominated_rollouts"], screened=metrics["distinct_screened"],
        )

    low, _ = astra_panel("astra-low", {"low": "astra"})
    high_ultra, reference = astra_panel("astra-high-ultra", {"high": "high", "ultra": "ultra"})
    panels.update(low)
    panels.update(high_ultra)
    plotted = read_csv(DATA / "kras-ranked-scores.csv")
    for policy, panel in panels.items():
        scores = panel.pop("scores")
        check(scores == [float(row[policy]) for row in plotted if row[policy] and row[policy].lower() != "nan"],
              f"KRAS figure series for {policy}")
        panel["best_boltz2"] = max(scores)
    return {"policies": panels, "mrtx1133_high_ultra": reference}


def thinking():
    instruct = read_json(EVIDENCE / "gx10-instruct-summary.json")
    analysis = instruct["evaluation"]["staged18"]["held_out_evaluation"]
    thinking_run = read_json(EVIDENCE / "gx10-thinking-summary.json")
    records = re.findall(r"new=(\d+\.\d+)/20.*full20=\d+/(\d+)",
                         (EVIDENCE / "gx10-thinking-update26-eval.txt").read_text())
    check(len(records) == 3, "Incomplete Thinking checkpoint evaluation")
    episodes = sum(int(n) for _, n in records)
    # The archived log rounds to two decimals. With eight episodes per task the
    # corresponding integer totals are uniquely determined by these means.
    total = sum(round(Decimal(task_mean) * int(n)) for task_mean, n in records)
    return {
        "instruct": dict(held_out=analysis["mean_distinct_qualifying_molecules_at_20"],
                         episodes=analysis["episodes"], timed_updates=instruct["updates"],
                         wall_seconds=instruct["wall_seconds"]),
        "thinking": dict(held_out=total / episodes, episodes=episodes, timed_updates=thinking_run["updates"],
                         wall_seconds=thinking_run["wall_seconds"], reasoning_token_cap=thinking_run["thinking_token_cap"]),
        "checkpoint_updates": 26,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore-rdkit", action="store_true", help="Regrade raw SMILES with the project's RDKit scorer.")
    args = parser.parse_args()
    result = {"rdkit": rdkit(args.rescore_rdkit), "kras": kras(), "thinking": thinking()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
