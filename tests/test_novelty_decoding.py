import pytest

from molrl.novelty_decoding import (
    SeenMoleculeEndBlock,
    SeenMoleculePrefixBlock,
    SeenMoleculePrefixPenalty,
    SeenQualifyingPrefixBlock,
    SeenThinkingAnswerPrefixBlock,
)


torch = pytest.importorskip("torch")


def test_thinking_repeat_block_waits_for_each_rows_generated_boundary():
    processor = SeenThinkingAnswerPrefixBlock(
        [[{"valid": True, "response_token_ids": [7, 8, 3, 4, 9]}],
         [{"valid": True, "response_token_ids": [7, 8, 4, 9]}]],
        prompt_width=2, eos_token_ids=[9], thinking_start=6, thinking_end=8,
    )

    def blocked(rows):
        scores = processor(torch.tensor(rows), torch.zeros(2, 10))
        return torch.nonzero(scores.isneginf()).tolist()

    assert blocked([[8, 6], [8, 6]]) == []
    assert blocked([[8, 6, 3], [8, 6, 4]]) == []
    assert blocked([[8, 6, 3, 8], [8, 6, 4, 7]]) == []
    assert blocked([[8, 6, 3, 8, 3], [8, 6, 4, 7, 8]]) == [[0, 4], [1, 4]]
    assert blocked([[8, 6, 3, 8, 3, 7], [8, 6, 4, 7, 8, 7]]) == []


def test_uses_only_valid_history_and_only_within_the_same_episode():
    processor = SeenMoleculePrefixBlock(
        [
            [
                {"valid": True, "response_token_ids": [3, 9]},
                {"valid": True, "response_token_ids": [5, 6, 9]},
                {"valid": False, "response_token_ids": [7, 9]},
            ],
            [{"valid": True, "response_token_ids": [4, 9]}],
        ],
        prompt_width=2,
        eos_token_ids=[9],
    )

    initial = processor(torch.tensor([[1, 2], [2, 1]]), torch.zeros(2, 10))
    assert torch.where(initial.isneginf())[0].tolist() == [0, 1]
    assert torch.where(initial.isneginf())[1].tolist() == [3, 4]

    after_prefix = processor(torch.tensor([[1, 2, 5], [2, 1, 5]]), torch.zeros(2, 10))
    assert torch.where(after_prefix.isneginf())[0].tolist() == [0]
    assert torch.where(after_prefix.isneginf())[1].tolist() == [6]

    no_match = processor(torch.tensor([[1, 2, 5, 6], [2, 1, 5, 6]]), torch.zeros(2, 10))
    assert torch.equal(no_match, torch.zeros(2, 10))


def test_repeat_penalty_and_stop_block_allow_different_continuations():
    episodes = [[{"valid": True, "response_token_ids": [3, 9]}]]
    penalty = SeenMoleculePrefixPenalty(episodes, 2, [9, 8])
    stop = SeenMoleculeEndBlock(episodes, 2, [9, 8])

    prompt = torch.tensor([[1, 2]])
    penalized = penalty(prompt, torch.zeros(1, 10))
    assert penalized[0, 3].item() == -3.0
    assert penalized.count_nonzero().item() == 1
    assert stop(prompt, torch.zeros(1, 10)).count_nonzero().item() == 0

    at_old_spelling = torch.tensor([[1, 2, 3]])
    stopped = stop(at_old_spelling, torch.zeros(1, 10))
    assert torch.where(stopped[0].isneginf())[0].tolist() == [8, 9]
    assert stopped[0, 4].item() == 0.0


def test_qualifying_only_block_preserves_valid_near_misses():
    episodes = [[
        {"valid": True, "constraints_satisfied": False, "response_token_ids": [3, 9]},
        {"valid": True, "constraints_satisfied": True, "response_token_ids": [4, 9]},
    ]]
    block = SeenQualifyingPrefixBlock(episodes, 2, [9])
    scores = block(torch.tensor([[1, 2]]), torch.zeros(1, 10))
    assert torch.where(scores[0].isneginf())[0].tolist() == [4]
