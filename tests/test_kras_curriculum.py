import pytest

from molrl.kras_curriculum import DockingBatcher, DockingPPO, Rollouts, measure, training_reward


FIRST = 'OC(c1ccccc1)(c1ccccc1)c1ccccc1'
SECOND = 'COc1ccc(S(=O)(=O)Nc2ccc(F)cc2)cc1'


class PolicyStub:
    settings = {'generation_batch': 2, 'family_similarity': 0.55}

    def __init__(self):
        self.responses = iter(((FIRST, FIRST), (FIRST, SECOND), (SECOND, 'C')))
        self.prompts = []

    def sample(self, prompts, seed):
        self.prompts.append(prompts)
        return [{'raw': raw, 'truncated': False} for raw in next(self.responses)]


class VerifierStub:
    def __init__(self):
        self.requests = []

    def score(self, keys):
        self.requests.extend(keys)
        return {key: {'runs': [{'score': -9.2, 'asp12_min_A': 3.8}]} for key in keys}


def test_batched_verifier_caches_scores_and_preserves_episode_credit():
    pytest.importorskip('modal')
    policy, verifier = PolicyStub(), VerifierStub()
    scoring_calls, steps = [], []
    chains, timing = Rollouts(policy, verifier, {'connectivity': ''}, 'Propose.\n').collect(
        2, 3, 9, -9, 0.25, before_scoring=lambda: scoring_calls.append(len(verifier.requests)),
        after_step=lambda step, _chains, _timing: steps.append(step))

    assert timing['new_verifier_inputs'] == len(set(verifier.requests)) == 2
    assert timing['verifier_batches'] == 2
    assert scoring_calls == [0, 1] and steps == [1, 2, 3]
    assert 'score -9.20' in policy.prompts[1][0]
    assert chains[0][0]['reward'] == pytest.approx(chains[1][0]['reward'])
    assert chains[0][0]['reward'] > training_reward(-9.2, -9, False)
    assert chains[0][1]['repeat'] and chains[0][1]['reward'] == 0
    assert chains[0][2]['new_near_family'] and chains[1][1]['new_near_family']
    assert chains[1][2]['score'] is None and chains[1][2]['reward'] == 0
    assert measure(chains, -9)['hit_rollouts'] == 2


def test_score_direction_cutoff_and_floor():
    assert training_reward(-10, -9, False) == 1
    assert training_reward(-9.5, -9, False) > training_reward(-8, -9, False)
    assert training_reward(-9, -9, False) > training_reward(-9, -11, False)
    assert 0 < training_reward(-3, -9, False) < training_reward(-8, -9, False)


def test_ppo_stages_reuse_docking_feedback_but_change_reward():
    pytest.importorskip('modal')
    verifier = VerifierStub()
    task = DockingPPO(DockingBatcher(verifier, ''), 'Propose.\n', -9.5)
    samples = [{'raw_output': FIRST, 'truncated': False}] * 2
    first, repeat = task.score_batch(samples, [[], [{'canonical': FIRST}]], 'validity')
    assert (first['reward'], repeat['reward']) == (1, 0)
    assert first['canonical'] == FIRST
    assert 'score -9.20' in task.prompt('shaping', [first])
    shaped, _ = task.score_batch(samples, [[], []], 'shaping')
    assert 0 < shaped['reward'] < 1
    hard, _ = task.score_batch(samples, [[], []], 'qualification')
    assert hard['reward'] == 0 and not hard['hit']
    assert verifier.requests == [FIRST]
