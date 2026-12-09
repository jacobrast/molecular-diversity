from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_PROPERTIES = {
    "molecular_weight",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
}


@dataclass(frozen=True)
class PropertyConstraint:
    property: str
    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        if self.property not in SUPPORTED_PROPERTIES:
            raise ValueError(f"Unsupported property: {self.property}")
        if self.minimum > self.maximum:
            raise ValueError(f"Minimum exceeds maximum for {self.property}")

    def contains(self, value: float) -> bool:
        return self.minimum <= value <= self.maximum

    def render(self) -> str:
        labels = {
            "molecular_weight": "molecular weight (Da)",
            "logp": "RDKit Crippen logP",
            "tpsa": "topological polar surface area (A^2)",
            "hbd": "hydrogen-bond donor count",
            "hba": "hydrogen-bond acceptor count",
            "rotatable_bonds": "rotatable-bond count",
        }
        return f"{labels[self.property]} in [{self.minimum:g}, {self.maximum:g}] inclusive"


@dataclass(frozen=True)
class MoleculeTask:
    id: str
    split: str
    description: str
    constraints: tuple[PropertyConstraint, ...]

    def prompt(self) -> str:
        lines = [
            "Design one molecule satisfying every constraint below:",
            *(f"- {constraint.render()}" for constraint in self.constraints),
            "Return exactly one SMILES string and no explanation.",
        ]
        return "\n".join(lines)


def _constraint_from_dict(raw: dict[str, Any]) -> PropertyConstraint:
    bounds = raw.get("range")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError(f"Constraint range must be a two-element list: {raw}")
    return PropertyConstraint(
        property=str(raw["property"]),
        minimum=float(bounds[0]),
        maximum=float(bounds[1]),
    )


def load_tasks(path: str | Path) -> tuple[str, list[MoleculeTask]]:
    path = Path(path)
    payload = yaml.safe_load(path.read_text())
    split = str(payload["split"])
    tasks: list[MoleculeTask] = []
    seen: set[str] = set()
    for raw in payload["tasks"]:
        task_id = str(raw["id"])
        if task_id in seen:
            raise ValueError(f"Duplicate task id: {task_id}")
        seen.add(task_id)
        tasks.append(
            MoleculeTask(
                id=task_id,
                split=split,
                description=str(raw["description"]),
                constraints=tuple(_constraint_from_dict(c) for c in raw["constraints"]),
            )
        )
    if not tasks:
        raise ValueError(f"No tasks found in {path}")
    return split, tasks

