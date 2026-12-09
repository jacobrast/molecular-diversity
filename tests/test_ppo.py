from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from molrl.ppo import (
    advantages_and_returns,
    episode_returns,
    episode_advantages_and_returns,
    molecular_novelty_rewards,
    prompt_scaffold_bonus,
    response_mask,
    terminal_rewards,
    scaffold_credit_key,
    weighted_terminal_rewards,
)


def test_any_valid_scaffold_rewards_off_spec_first_occurrence_but_never_invalid_or_empty():
    from molrl.chem import evaluate_smiles
    from molrl.tasks import MoleculeTask, PropertyConstraint

    task = MoleculeTask("t", "development", "test", (PropertyConstraint("molecular_weight", 100, 300),))
    outputs = ["c1ccccc1", "CCc1ccccc1", "c1ccncc1", "CCc1ccncc1", "c1ccc2ccccc2c1", "C1", "CCCCCCCCO"]
    scored = [evaluate_smiles(smiles, task) for smiles in outputs]
    base, qualifying = terminal_rewards(scored)
    other_base, valid = terminal_rewards(scored, any_valid_scaffold=True)
    assert base == other_base == [0, 1, 0, 1, 1, 0, 1]
    assert qualifying == [0, 1, 0, 1, 1, 0, 0]
    assert valid == [1, 0, 1, 0, 1, 0, 0]
    assert weighted_terminal_rewards(base, valid, 0.0, 1.0) == valid
    assert terminal_rewards(scored[:1], any_valid_scaffold=True)[1] == [1]
    assert scaffold_credit_key(SimpleNamespace(valid=False, scaffold_smiles="invalid"), any_valid_scaffold=True) is None
    assert scaffold_credit_key(SimpleNamespace(valid=True, scaffold_smiles=""), any_valid_scaffold=True) is None


def test_any_valid_reward_does_not_change_qualifying_prompt_memory():
    from molrl.chem import evaluate_smiles
    from molrl.diversity_decode import with_concise_scaffold_history
    from molrl.tasks import MoleculeTask, PropertyConstraint

    task = MoleculeTask("t", "development", "test", (PropertyConstraint("molecular_weight", 100, 300),))
    off_spec, passing = [evaluate_smiles(smiles, task) for smiles in ["c1ccccc1", "CCc1ccccc1"]]
    assert terminal_rewards([off_spec, passing], any_valid_scaffold=True)[1] == [1, 0]
    shown = [item.qualifying_scaffold for item in [off_spec] if item.qualifying_scaffold]
    assert with_concise_scaffold_history("task", shown) == "task"
    shown = [item.qualifying_scaffold for item in [off_spec, passing] if item.qualifying_scaffold]
    assert with_concise_scaffold_history("task", shown) == "task\nKeep the constraints. Prefer a different core than c1ccccc1."


def test_scaffold_credit_resets_per_prompt_and_ignores_repeats_and_empty_keys():
    scores = [
        SimpleNamespace(task_reward=reward, qualifying_scaffold=scaffold)
        for reward, scaffold in [(1, "ring"), (1, "ring"), (0, None), (1, ""), (1, "other")]
    ]
    assert terminal_rewards(scores) == ([1, 1, 0, 1, 1], [1, 0, 0, 0, 1])
    assert terminal_rewards(scores[:1]) == ([1], [1])
    base, bonuses = terminal_rewards(scores)
    assert weighted_terminal_rewards(base, bonuses, 0.0, 1.0) == [1, 0, 0, 0, 1]
    assert terminal_rewards(scores, additional_only=True) == ([1, 1, 0, 1, 1], [0, 0, 0, 0, 1])
    assert terminal_rewards(scores[:2], additional_only=True) == ([1, 1], [0, 0])
    base, balanced = terminal_rewards(scores, frequency_exponent=1.0)
    assert base == [1, 1, 0, 1, 1]
    assert balanced == [0.5, 0.5, 0, 0, 1.0]
    _, subset_credit = terminal_rewards(scores, marginal_budget=2)
    assert subset_credit == [0.75, 0.75, 0, 0, 1.0]
    _, full_batch_credit = terminal_rewards(scores, marginal_budget=5)
    assert full_batch_credit == [0, 0, 0, 0, 1.0]


def test_full_prompt_history_matches_first_seen_reward():
    keys = ["old", None, "new", "other", "old", "", "new", "fresh"]
    shown = []
    actual = []
    for key in keys:
        actual.append(prompt_scaffold_bonus(key, shown))
        if key and key not in shown:
            shown.append(key)
    scores = [SimpleNamespace(task_reward=0, qualifying_scaffold=key) for key in keys]
    assert actual == terminal_rewards(scores)[1] == [1, 0, 1, 1, 0, 0, 0, 1]


def test_whole_molecule_novelty_includes_acyclic_and_ignores_off_spec():
    scores = [SimpleNamespace(constraints_satisfied=on_spec, canonical_smiles=smiles)
              for on_spec, smiles in [(False, "CCN"), (True, "CCO"), (True, "CCO"), (True, "CCN")]]
    rewards = molecular_novelty_rewards(scores)
    assert rewards[:3] == [0.0, 1.0, 0.0]
    assert 0 < rewards[3] < 1


def test_episode_return_reaches_earlier_attempts_and_excludes_padding():
    earlier = (torch.tensor([[-0.5, 0.0, 99.0]]), torch.tensor([[True, True, False]]))
    later = (torch.tensor([[-0.5, 3.0]]), torch.tensor([[True, True]]))
    first, second = episode_returns([earlier, later])
    torch.testing.assert_close(first, torch.tensor([[2.0, 2.5, 0.0]]))
    torch.testing.assert_close(second, torch.tensor([[2.5, 3.0]]))


def test_cross_attempt_gae_matches_each_episode_without_padding_or_cross_talk():
    parts = [
        (torch.tensor([[0.0, 0.0, 99.0], [0.0, 99.0, 99.0]]),
         torch.tensor([[0.1, 0.2, 100.0], [0.3, 100.0, 100.0]]),
         torch.tensor([[True, True, False], [True, False, False]])),
        (torch.tensor([[0.0, 1.0, 99.0], [0.0, 5.0, 0.0]]),
         torch.tensor([[0.4, 0.5, 100.0], [0.6, 0.7, 0.8]]),
         torch.tensor([[True, True, False], [True, True, True]])),
    ]
    for coefficient in (0.95, 1.0):
        actual = episode_advantages_and_returns(parts, coefficient)
        for episode in range(2):
            rewards = torch.cat([r[episode][m[episode]] for r, _, m in parts]).unsqueeze(0)
            values = torch.cat([v[episode][m[episode]] for _, v, m in parts]).unsqueeze(0)
            expected = advantages_and_returns(rewards, values, torch.ones_like(rewards, dtype=torch.bool), coefficient)
            for output in (0, 1):
                combined = torch.cat([result[output][episode][part[2][episode]]
                                      for result, part in zip(actual, parts, strict=True)])
                torch.testing.assert_close(combined, expected[output][0])
        assert actual[0][0][0, 0] > 0
        assert not actual[0][0][0, 2]


def test_terminal_reward_does_not_propagate_through_padding():
    mask = response_mask(torch.tensor([[7, 9, 0], [7, 8, 6]]), torch.tensor([9]))
    assert mask.tolist() == [[True, True, False], [True, True, True]]
    rewards = torch.tensor([[0.0, 1.0, 100.0], [0.0, 0.0, 2.0]])
    values = torch.tensor([[0.5, 0.25, 100.0], [0.5, 0.25, 0.0]])
    advantages, returns = advantages_and_returns(rewards, values, mask, gae_lambda=1.0)
    torch.testing.assert_close(advantages, torch.tensor([[0.5, 0.75, 0.0], [1.5, 1.75, 2.0]]))
    torch.testing.assert_close(returns, torch.tensor([[1.0, 1.0, 0.0], [2.0, 2.0, 2.0]]))


def test_ppo_optimizer_increases_probability_of_known_rewarded_action(monkeypatch):
    """A CPU bandit checks the production PPO update's policy-gradient direction."""
    import molrl.ppo as ppo

    logits = torch.nn.Parameter(torch.zeros(2))
    sequences = torch.tensor([[0, 0], [0, 1]])
    mask = torch.ones((2, 1), dtype=torch.bool)
    old_logprobs = torch.full((2, 1), -torch.log(torch.tensor(2.0)).item())

    def stats(policy, head, ids, prompt_length, attention):
        logprobs = torch.log_softmax(logits, dim=0)[ids[:, -1]].unsqueeze(1)
        return logprobs, torch.zeros_like(logprobs)

    monkeypatch.setattr(ppo, "token_stats", stats)
    groups = [(sequences, 1, torch.ones_like(sequences), mask, old_logprobs,
               torch.tensor([[1.0], [-1.0]]), torch.zeros((2, 1)), torch.zeros((2, 1)))]
    optimizer = torch.optim.AdamW([logits], lr=0.01)
    loss, norm = ppo.ppo_step(None, None, optimizer, [logits], groups, ppo.PPOConfig(), 2)
    assert torch.isfinite(torch.tensor(loss)) and norm > 0
    assert torch.softmax(logits, dim=0)[0].item() > 0.5


def test_constant_token_advantages_do_not_create_actor_gradient(monkeypatch):
    import molrl.ppo as ppo
    logits=torch.nn.Parameter(torch.zeros(2))
    def stats(policy,head,ids,prompt_length,attention):
        return torch.log_softmax(logits,-1)[ids[:,-1]].unsqueeze(1),torch.zeros((128,1))
    monkeypatch.setattr(ppo,'token_stats',stats)
    ids=torch.zeros((128,2),dtype=torch.long)
    mask=torch.ones((128,1),dtype=torch.bool)
    old=torch.full((128,1),-torch.log(torch.tensor(2.)).item())
    groups=[(ids,1,torch.ones_like(ids),mask,old,torch.full((128,1),-13.799147),torch.zeros((128,1)),torch.zeros((128,1)))]
    optimizer=torch.optim.SGD([logits],lr=.1)
    ppo.ppo_step(None,None,optimizer,[logits],groups,ppo.PPOConfig(),128)
    torch.testing.assert_close(logits,torch.zeros(2),atol=0,rtol=0)
