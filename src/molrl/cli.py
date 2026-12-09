from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from molrl.evaluate import evaluate_tasks, save_run
from molrl.generation import FixtureGenerator, TransformersQwenGenerator
from molrl.tasks import load_tasks


def _resolved_path(config_path: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def _build_generator(config_path: Path, raw: dict[str, Any]):
    backend = raw["backend"]
    if backend == "fixture":
        return FixtureGenerator(_resolved_path(config_path, raw["fixture_path"]))
    if backend == "transformers":
        return TransformersQwenGenerator(
            model_name=str(raw["model_name"]),
            revision=str(raw.get("revision", "main")),
            local_files_only=bool(raw.get("local_files_only", True)),
            device=str(raw.get("device", "auto")),
            temperature=float(raw.get("temperature", 1.0)),
            top_p=float(raw.get("top_p", 0.95)),
            max_new_tokens=int(raw.get("max_new_tokens", 64)),
            thinking=bool(raw.get("thinking", False)),
            adapter_path=(
                _resolved_path(config_path, raw["adapter_path"])
                if "adapter_path" in raw else None
            ),
        )
    raise ValueError(f"Unknown backend: {backend}")


def run(
    config_file: str | Path,
    output_override: str | None = None,
    *,
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config_path = Path(config_file).resolve()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text())
    if config_overrides:
        raw.update(config_overrides)
    tasks_path = _resolved_path(config_path, raw["tasks_path"])
    split, tasks = load_tasks(tasks_path)
    expected_split = raw.get("expected_split")
    if expected_split is not None and split != expected_split:
        raise ValueError(f"Expected split {expected_split!r}, got {split!r}")
    generator = _build_generator(config_path, raw["generation"])
    budget = int(raw.get("attempt_budget", 20))
    records, summary = evaluate_tasks(
        tasks,
        generator,
        attempt_budget=budget,
        base_seed=int(raw["base_seed"]),
        empty_scaffold_policy=str(raw.get("empty_scaffold_policy", "exclude")),
    )
    summary["run_name"] = str(raw.get("run_name", config_path.stem))
    summary["run_purpose"] = str(raw.get("run_purpose", "unspecified"))
    output_dir = (
        Path(output_override).resolve()
        if output_override
        else _resolved_path(config_path, raw["output_dir"])
    )
    resolved_config = {
        **raw,
        "config_file": str(config_path),
        "tasks_path": str(tasks_path),
        "output_dir": str(output_dir),
        "observed_split": split,
        "exact_prompts": {task.id: task.prompt() for task in tasks},
        "tasks": [
            {
                "id": task.id,
                "split": task.split,
                "description": task.description,
                "constraints": [
                    {
                        "property": constraint.property,
                        "minimum": constraint.minimum,
                        "maximum": constraint.maximum,
                    }
                    for constraint in task.constraints
                ],
            }
            for task in tasks
        ],
    }
    paths = save_run(records, summary, output_dir, resolved_config=resolved_config)
    return {
        "attempts": str(paths[0]),
        "summary": str(paths[1]),
        "resolved_config": str(paths[2]),
        "aggregate": summary["aggregate"],
        "result_provenance": summary["result_provenance"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the molecular VTC pilot evaluator")
    parser.add_argument("--config", required=True, help="YAML run configuration")
    parser.add_argument("--output-dir", help="Override the configured output directory")
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

