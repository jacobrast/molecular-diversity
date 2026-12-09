from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from molrl.tasks import MoleculeTask


@dataclass(frozen=True)
class MoleculeEvaluation:
    valid: bool
    canonical_smiles: str | None
    descriptors: dict[str, float] | None
    constraint_checks: dict[str, bool] | None
    constraints_satisfied: bool
    task_reward: float
    scaffold_smiles: str | None
    scaffold_eligible: bool
    qualifying_scaffold: str | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    return {
        "molecular_weight": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": float(Lipinski.NumHDonors(mol)),
        "hba": float(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": float(Lipinski.NumRotatableBonds(mol)),
    }


def evaluate_smiles(
    smiles: str | None,
    task: MoleculeTask,
    *,
    empty_scaffold_policy: str = "exclude",
) -> MoleculeEvaluation:
    """Parse, sanitize, score constraints, and map one SMILES to a scaffold.

    Empty/acyclic Murcko scaffolds are valid molecules and may earn task reward,
    but the default pilot policy excludes them from scaffold coverage.
    """
    if empty_scaffold_policy not in {"exclude", "include"}:
        raise ValueError("empty_scaffold_policy must be 'exclude' or 'include'")
    if smiles is None or not smiles.strip():
        return MoleculeEvaluation(
            valid=False,
            canonical_smiles=None,
            descriptors=None,
            constraint_checks=None,
            constraints_satisfied=False,
            task_reward=0.0,
            scaffold_smiles=None,
            scaffold_eligible=False,
            qualifying_scaffold=None,
            error="empty extracted SMILES",
        )
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
        if mol is None:
            raise ValueError("RDKit could not parse and sanitize SMILES")
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        descriptors = compute_descriptors(mol)
        checks = {
            constraint.property: constraint.contains(descriptors[constraint.property])
            for constraint in task.constraints
        }
        on_spec = all(checks.values())
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold = Chem.MolToSmiles(
            scaffold_mol, canonical=True, isomericSmiles=True
        )
        scaffold_eligible = bool(scaffold) or empty_scaffold_policy == "include"
        qualifying = scaffold if on_spec and scaffold_eligible else None
        return MoleculeEvaluation(
            valid=True,
            canonical_smiles=canonical,
            descriptors=descriptors,
            constraint_checks=checks,
            constraints_satisfied=on_spec,
            task_reward=1.0 if on_spec else 0.0,
            scaffold_smiles=scaffold,
            scaffold_eligible=scaffold_eligible,
            qualifying_scaffold=qualifying,
            error=None,
        )
    except Exception as exc:  # RDKit can raise several parse/sanitize exception types.
        return MoleculeEvaluation(
            valid=False,
            canonical_smiles=None,
            descriptors=None,
            constraint_checks=None,
            constraints_satisfied=False,
            task_reward=0.0,
            scaffold_smiles=None,
            scaffold_eligible=False,
            qualifying_scaffold=None,
            error=f"{type(exc).__name__}: {exc}",
        )

