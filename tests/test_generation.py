import pytest

from molrl.generation import (
    BatchedQwenGenerator,
    FinalAnswerBudget,
    GenerationResult,
    ThinkingBudget,
    extract_smiles,
    final_answer_tokens,
    forced_reasoning_positions,
    strict_reasoning_answer,
)


def test_batched_generation_reuses_one_rng_seed_and_preserves_attempt_order():
    class BatchModel:
        model_name = "fixture"
        settings = {}

        def generate_batch(self, prompt, *, seed, size):
            return [GenerationResult(raw_output=prompt, batch_seed=seed, batch_index=i) for i in range(size)]

    generator = BatchedQwenGenerator(BatchModel(), size=5, attempt_budget=7)
    results = [generator.generate("SMILES", task_id="dev", attempt=i, seed=99 + i) for i in range(1, 8)]
    assert [(x.batch_seed, x.batch_index) for x in results] == [
        (100, 0), (100, 1), (100, 2), (100, 3), (100, 4), (105, 0), (105, 1),
    ]
    assert final_answer_tokens([1, 2, 151668, 3], 151668) == [3]
    assert final_answer_tokens([1, 2], 151668) is None


def test_thinking_limit_only_forces_rows_still_in_reasoning():
    torch = pytest.importorskip("torch")
    limiter = ThinkingBudget(prompt_tokens=2, reasoning_tokens=2, end_token=3)
    input_ids = torch.tensor([[3, 0, 0, 1], [3, 0, 3, 1]])
    scores = torch.ones((2, 4))
    assert torch.equal(limiter(input_ids[:, :-1], scores), scores)
    limited = limiter(input_ids, scores.clone())
    assert limited[0].argmax().item() == 3
    assert torch.isneginf(limited[0, :3]).all()
    assert torch.equal(limited[1], scores[1])


def test_answer_budget_starts_after_each_samples_generated_boundary():
    torch = pytest.importorskip("torch")
    limiter = FinalAnswerBudget(prompt_tokens=2, answer_tokens=2, thinking_end_token=3, eos_token=4)
    input_ids = torch.tensor([[3, 0, 3, 1, 1], [3, 0, 1, 3, 1], [3, 0, 1, 1, 1]])
    scores = torch.ones((3, 5))
    limited = limiter(input_ids, scores.clone())
    assert torch.isneginf(limited[0, :4]).all()
    assert limited[0, 4].item() == 0.0
    assert torch.equal(limited[1:], scores[1:])


def test_strict_reasoning_answer_rejects_multiple_or_reopened_blocks():
    assert strict_reasoning_answer([1, 2, 3, 7], 1, 3) == ([7], 2, False)
    assert strict_reasoning_answer([1, 2, 3, 1, 7], 1, 3) == (None, 2, True)
    assert strict_reasoning_answer([1, 2, 3, 9, 3, 7], 1, 3) == (None, 2, True)
    assert strict_reasoning_answer([1, 2, 7], 1, 3) == (None, 3, False)


def test_ppo_excludes_forced_reasoning_boundary_and_forced_eos():
    from molrl.string_curriculum_train import sampled_response_positions

    tokens = [1, 2, 3, 7, 8, 9]
    forced = forced_reasoning_positions(tokens, thinking_end=3, reasoning_budget=2, answer_budget=2, forced_eos=9)
    assert forced == [2, 5]
    assert sampled_response_positions({"response_tokens": len(tokens), "forced_token_positions": forced}) == [0, 1, 3, 4]
    assert forced_reasoning_positions([1, 3, 7, 9], 3, 2, 2, 9) == []
    assert forced_reasoning_positions([1, 3, 7, 8], 3, 2, 2, 9) == []
    assert forced_reasoning_positions([1, 2, 3, 7, 8], 3, 2, 2, 9) == [2]
    assert sampled_response_positions({"response_tokens": 3}) == [0, 1, 2]


def test_ppo_answer_actions_keep_sampled_tokens_only_after_a_valid_reasoning_boundary():
    from molrl.string_curriculum_train import sampled_response_positions

    row = {"response_tokens": 6, "reasoning_tokens": 2, "reasoning_complete": True,
           "malformed_reasoning_boundary": False, "forced_token_positions": [2, 5]}
    assert sampled_response_positions(row, answer_only=True) == [3, 4]
    assert sampled_response_positions({**row, "forced_token_positions": []}, answer_only=True) == [3, 4, 5]
    assert sampled_response_positions({**row, "malformed_reasoning_boundary": True}, answer_only=True) == []
    assert sampled_response_positions({**row, "reasoning_complete": False}, answer_only=True) == []
    assert sampled_response_positions({**row, "response_tokens": 3}, answer_only=True) == []


def test_extracts_plain_prefixed_fenced_and_post_thinking_smiles() -> None:
    assert extract_smiles("CCO") == "CCO"
    assert extract_smiles("SMILES: c1ccccc1") == "c1ccccc1"
    assert extract_smiles("```smiles\nCCO\n```") == "CCO"
    assert extract_smiles("<think>reasoning</think>\nCCO") == "CCO"


def test_does_not_search_explanatory_prose_for_a_smiles_substring() -> None:
    assert extract_smiles("Here is a molecule: CCO") is None
    assert extract_smiles("") is None

