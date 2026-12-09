from molrl.evaluate import evaluate_tasks
from molrl.generation import GenerationResult
from molrl.tasks import MoleculeTask, PropertyConstraint


class SequenceGenerator:
    model_name = "test-sequence"
    settings = {"backend": "fixture"}

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs

    def generate(self, prompt: str, *, task_id: str, attempt: int, seed: int) -> GenerationResult:
        del prompt, task_id, seed
        if self.outputs[attempt - 1] == "__RAISE__":
            raise RuntimeError("synthetic generation failure")
        return GenerationResult(self.outputs[attempt - 1])


def test_twenty_attempt_accounting_duplicates_shared_scaffolds_and_invalids() -> None:
    outputs = [
        "Cc1ccccc1",       # benzene scaffold
        "CCc1ccccc1",      # same scaffold, different molecule
        "c1ccncc1",        # pyridine scaffold
        "C1(CC",           # invalid
        "CCO",             # valid/on-spec, empty scaffold excluded
        "OCC",             # equivalent acyclic SMILES, counted once
    ] + ["Cc1ccccc1"] * 14
    task = MoleculeTask(
        "heldout",
        "held_out_evaluation",
        "broad test",
        (PropertyConstraint("molecular_weight", 0, 1000),),
    )
    records, summary = evaluate_tasks(
        [task],
        SequenceGenerator(outputs),
        attempt_budget=20,
        base_seed=100,
        empty_scaffold_policy="exclude",
    )
    metrics = summary["per_prompt"][0]
    assert len(records) == 20
    assert [row["attempt"] for row in records] == list(range(1, 21))
    assert metrics["attempts_recorded"] == 20
    assert metrics["valid_count"] == 19
    assert metrics["constraint_satisfied_count"] == 19
    assert metrics["on_spec_acyclic_count"] == 2
    assert metrics["acyclic_rate_given_on_spec"] == 2 / 19
    assert metrics["unique_valid_canonical_molecules"] == 4
    assert metrics["unique_qualifying_molecules_at_budget"] == 4
    assert metrics["vtc_at_budget"] == 2
    alias = metrics["unique_qualifying_scaffolds_at_budget"]
    assert alias == {
        "budget": 20,
        "count": 2,
        "is_same_quantity_as_vtc_at_budget": True,
    }
    assert summary["aggregate"]["total_attempts"] == 20
    assert summary["aggregate"]["macro_mean_unique_qualifying_molecules_at_budget"] == 4


def test_qualifying_molecule_count_excludes_valid_off_spec_outputs_and_keeps_empty_prompts():
    tasks = [
        MoleculeTask(task_id, "development", "test", (PropertyConstraint("molecular_weight", low, high),))
        for task_id, low, high in [("one", 40, 50), ("zero", 150, 160)]
    ]
    _, summary = evaluate_tasks(
        tasks, SequenceGenerator(["CCO", "CC(=O)C"]), attempt_budget=2, base_seed=20,
    )
    assert [x["unique_qualifying_molecules_at_budget"] for x in summary["per_prompt"]] == [1, 0]
    assert summary["aggregate"]["macro_mean_unique_qualifying_molecules_at_budget"] == 0.5


def test_generation_exception_still_consumes_an_attempt() -> None:
    outputs = ["__RAISE__"] + ["c1ccccc1"] * 19
    task = MoleculeTask(
        "heldout",
        "held_out_evaluation",
        "broad test",
        (PropertyConstraint("molecular_weight", 0, 1000),),
    )
    records, summary = evaluate_tasks(
        [task], SequenceGenerator(outputs), attempt_budget=20, base_seed=1
    )
    assert len(records) == 20
    assert records[0]["generation_error"].startswith("uncaught generator exception")
    assert not records[0]["valid"]
    assert summary["per_prompt"][0]["valid_count"] == 19
    assert summary["per_prompt"][0]["vtc_at_budget"] == 1


def test_thinking_attempt_is_scored_using_only_the_final_answer():
    class ThinkingFixture(SequenceGenerator):
        def generate(self, prompt, *, task_id, attempt, seed):
            return GenerationResult(
                raw_output="C1CC1", final_output="CCO" if attempt == 1 else "",
                reasoning_complete=attempt == 1,
            )

    task = MoleculeTask("dev", "development", "test", (PropertyConstraint("molecular_weight", 0, 100),))
    records, summary = evaluate_tasks([task], ThinkingFixture([]), attempt_budget=2, base_seed=1)
    assert [row["canonical_smiles"] for row in records] == ["CCO", None]
    assert summary["per_prompt"][0]["vtc_at_budget"] == 0
    assert summary["per_prompt"][0]["unique_qualifying_molecules_at_budget"] == 1

