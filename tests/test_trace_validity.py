import pytest

from molrl.generation import DelayedThinkingTag
from molrl.trace_validity import THINKING_PREFILL, score_trace_feedback, trace_candidates, whole_trace_candidates


class CharacterTokenizer:
    def decode(self, tokens, **kwargs):
        del kwargs
        return "".join(chr(token) for token in tokens)


def candidate_row(text, final=None):
    return {"reasoning_complete": True, "malformed_reasoning_boundary": False, "reasoning_tokens": len(text),
            "response_token_ids": [ord(char) for char in text + "\nCandidate: C"], "history_before": [],
            "canonical_smiles": final, "reward": 1.0}


def test_candidate_slots_keep_invalid_payloads_and_ignore_post_boundary_tags():
    tokenizer = CharacterTokenizer()
    text = "Thoughts\nCandidate: CCO\nCandidate: bad phrase\nCandidate: \n"
    slots = trace_candidates(candidate_row(text), tokenizer)
    assert [slot["canonical_smiles"] for slot in slots] == ["CCO", None, None]
    assert ["".join(text[index] for index in slot["positions"]) for slot in slots] == ["CCO", "bad phrase", ""]


def test_prefilled_marker_has_no_sampled_actions():
    row = candidate_row(" CCO\nI should check it.")
    row["thinking_prefill"] = THINKING_PREFILL
    slot, = trace_candidates(row, CharacterTokenizer())
    assert slot["canonical_smiles"] == "CCO"
    assert slot["positions"] == [1, 2, 3]


def test_delayed_tag_only_inserts_in_rows_still_thinking():
    torch = pytest.importorskip("torch")
    tag = DelayedThinkingTag(prompt_tokens=2, start=2, marker=[6, 7], thinking_end=8)
    before = torch.tensor([[1, 2, 3], [1, 2, 8]])
    assert torch.equal(tag(before, torch.zeros(2, 10)), torch.zeros(2, 10))
    first = tag(torch.tensor([[1, 2, 3, 4], [1, 2, 8, 5]]), torch.zeros(2, 10))
    second = tag(torch.tensor([[1, 2, 3, 4, 6], [1, 2, 8, 5, 3]]), torch.zeros(2, 10))
    assert torch.where(first[0].isfinite())[0].tolist() == [6]
    assert torch.where(second[0].isfinite())[0].tolist() == [7]
    assert torch.equal(first[1], torch.zeros(10)) and torch.equal(second[1], torch.zeros(10))


def test_validity_feedback_is_signed_and_only_changes_trace_credit():
    tokenizer = CharacterTokenizer()
    rows = [candidate_row("Candidate: CCO"), candidate_row("Candidate: XX")]
    summary = score_trace_feedback([{"rows": [row]} for row in rows], tokenizer, validity_weight=0.25, diversity_weight=0)
    good, bad = [row["trace_action_advantages"] for row in rows]
    assert sum(credit for _, credit in good) == 0.25
    assert sum(credit for _, credit in bad) == -0.25
    assert all(row["reward"] == 1 for row in rows)
    assert summary["candidate_slots"] == 2 and summary["credited_tokens"] == 5


def test_diversity_credit_requires_a_prior_eligible_set():
    tokenizer = CharacterTokenizer()
    first = [candidate_row("Candidate: CCO"), candidate_row("Candidate: CCO")]
    second = [candidate_row("Candidate: CCN"), candidate_row("Candidate: CCO")]
    episodes = [{"rows": [a, b]} for a, b in zip(first, second, strict=True)]
    summary = score_trace_feedback(episodes, tokenizer, validity_weight=0, diversity_weight=0.25)
    assert all("trace_action_advantages" not in row for row in first)
    assert [sum(value for _, value in row["trace_action_advantages"]) for row in second] == [0.25, -0.25]
    assert summary["comparable_trace_pairs"] == 2


def test_whole_trace_uses_prose_mentions_and_deduplicates_and_excludes_answers():
    text = 'Try " CCO ", OCC, or CCN. Candidate COC looks different.\nCandidate: CS'
    row = candidate_row(text, final="CS")
    row["history_before"] = ["CCN"]
    candidates = whole_trace_candidates(row, CharacterTokenizer())
    assert set(candidates) == {"CCO", "COC"}
    assert ["".join(text[index] for index in indices) for indices in candidates.values()] == ["CCO", "COC"]


def test_whole_trace_diversity_can_credit_molecules_outside_candidate_lines():
    first = [candidate_row('Could use "CCO".'), candidate_row('Could use "CCO".')]
    second = [candidate_row('Could use "CCN".'), candidate_row('Could use "CCO".')]
    episodes = [{"rows": [a, b]} for a, b in zip(first, second, strict=True)]
    kwargs = {"validity_weight": 0.25, "diversity_weight": 0.25}
    assert score_trace_feedback(episodes, CharacterTokenizer(), **kwargs)["credited_tokens"] == 0
    summary = score_trace_feedback(episodes, CharacterTokenizer(), diversity_scope="whole_trace", **kwargs)
    assert summary["aligned_diversity_candidates"] == 4 and summary["credited_tokens"] == 6
    assert [sum(value for _, value in row["trace_action_advantages"]) for row in second] == [0.25, -0.25]


def test_untagged_validity_credits_unique_smiles_and_ignores_prose_and_fragments():
    good = candidate_row('In switch-II, try " CCO " or OCC. The C=O bond is fixed.')
    bad = candidate_row('Switch II has room for CC1CC. The mass is C=12. Acetoxy is -OC(O)CH3.')
    summary = score_trace_feedback([{"rows": [good]}, {"rows": [bad]}], CharacterTokenizer(),
                                   validity_weight=0.25, diversity_weight=0,
                                   validity_scope="whole_trace", diversity_scope="whole_trace")
    assert summary["candidate_slots"] == 2 and summary["valid_slots"] == 1
    assert summary["extracted_traces"] == 2
    for row, smiles, value in ((good, "CCO", 0.25), (bad, "CC1CC", -0.25)):
        positions, credits = zip(*row["trace_action_advantages"])
        assert "".join(chr(row["response_token_ids"][index]) for index in positions) == smiles
        assert sum(credits) == pytest.approx(value)
        assert row["reward"] == 1.0


def test_proximity_credit_favors_closer_valid_candidates_and_skips_history():
    class ProximityScorer:
        def score(self, raw, history, stage):
            assert history == [] and stage == "qual_fixture"
            return {"constraint_proximity": {"CCO": 1.0, "CCC": 0.5}[raw]}

    tokenizer = CharacterTokenizer()
    good = candidate_row("Candidate: CCO", final="CCO")
    near = candidate_row("Candidate: CCC")
    copied = candidate_row("Candidate: CCO")
    copied["history_before"] = ["OCC"]
    for row in (good, near, copied):
        row["stage"] = "qual_fixture"
    summary = score_trace_feedback([{"rows": [row]} for row in (good, near, copied)], tokenizer, validity_weight=0.25,
                                   diversity_weight=0, proximity_weight=0.25, task_api=ProximityScorer())
    assert summary["mean_candidate_proximity"] == 0.75
    assert summary["qualifying_proximity_candidates"] == 1
    assert sum(value for _, value in good["trace_action_advantages"]) == pytest.approx(0.125)
    assert sum(value for _, value in near["trace_action_advantages"]) == pytest.approx(-0.125)
    assert "trace_action_advantages" not in copied
