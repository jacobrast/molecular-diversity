from molrl.chem import evaluate_smiles
from molrl.tasks import MoleculeTask, PropertyConstraint


def task(*constraints: PropertyConstraint) -> MoleculeTask:
    return MoleculeTask("test", "test", "test", constraints)


def test_invalid_smiles_is_not_valid_or_rewarded() -> None:
    result = evaluate_smiles(
        "C1(CC",
        task(PropertyConstraint("molecular_weight", 0, 1000)),
    )
    assert not result.valid
    assert not result.constraints_satisfied
    assert result.task_reward == 0.0
    assert result.qualifying_scaffold is None


def test_valid_molecule_can_pass_or_fail_constraints() -> None:
    passing = evaluate_smiles(
        "c1ccccc1",
        task(PropertyConstraint("molecular_weight", 70, 90)),
    )
    failing = evaluate_smiles(
        "c1ccccc1",
        task(PropertyConstraint("molecular_weight", 100, 200)),
    )
    assert passing.valid and passing.constraints_satisfied and passing.task_reward == 1.0
    assert failing.valid and not failing.constraints_satisfied and failing.task_reward == 0.0


def test_equivalent_smiles_have_same_canonical_identity() -> None:
    broad = task(PropertyConstraint("molecular_weight", 0, 1000))
    first = evaluate_smiles("CCO", broad)
    second = evaluate_smiles("OCC", broad)
    assert first.canonical_smiles == second.canonical_smiles


def test_different_molecules_can_share_one_scaffold() -> None:
    broad = task(PropertyConstraint("molecular_weight", 0, 1000))
    toluene = evaluate_smiles("Cc1ccccc1", broad)
    ethylbenzene = evaluate_smiles("CCc1ccccc1", broad)
    assert toluene.canonical_smiles != ethylbenzene.canonical_smiles
    assert toluene.qualifying_scaffold == ethylbenzene.qualifying_scaffold == "c1ccccc1"


def test_empty_scaffold_is_valid_and_rewarded_but_not_coverage_eligible() -> None:
    broad = task(PropertyConstraint("molecular_weight", 0, 1000))
    result = evaluate_smiles("CCO", broad, empty_scaffold_policy="exclude")
    assert result.valid
    assert result.constraints_satisfied
    assert result.task_reward == 1.0
    assert result.scaffold_smiles == ""
    assert not result.scaffold_eligible
    assert result.qualifying_scaffold is None

