"""Batched on-policy rollouts with the fixed-pocket KRAS verifier."""

from math import exp
from time import perf_counter

from molrl.needle_diversity import introduces_family


def training_reward(score, cutoff, repeat):
    if score is None or repeat:
        return 0.0
    progress = min(1.0, max(0.0, (cutoff + 2.0 - score) / 3.0))
    return 0.05 + 0.95 * progress


class DockingBatcher:
    def __init__(self, verifier, native_graph):
        from run_kras_docking_followup import classify

        self.verifier = verifier
        self.native_graph = native_graph
        self.classify = classify
        self.cache = {}

    def score(self, responses, *, before_scoring=None):
        pending = {}
        rows = []
        for response in responses:
            row = dict(response, score=None)
            if response['truncated']:
                row['error'] = 'truncated generation'
            else:
                row.update(self.classify(response['raw'], self.native_graph))
            if 'error' not in row and row['canonical'] not in self.cache:
                pending[row['canonical']] = None
            rows.append(row)
        if pending:
            if before_scoring is not None:
                before_scoring()
            results = self.verifier.score(list(pending))
            if results.keys() != pending.keys():
                raise RuntimeError('Uni-Dock response did not match the requested batch')
            for key, value in results.items():
                if 'error' in value:
                    self.cache[key] = value
                else:
                    run, = value['runs']
                    if 'score' not in run:
                        raise RuntimeError(f'Uni-Dock returned an unusable pose: {run.get("error")}')
                    self.cache[key] = run
        for row in rows:
            if 'error' not in row:
                row.update(self.cache[row['canonical']])
        return rows, len(pending)


class DockingPPO:
    """The original three reward types with docking as the qualification task."""

    metric_key = 'hit_scaffolds'

    def __init__(self, docking, prompt, cutoff):
        from run_kras_docking_followup import feedback

        self.docking = docking
        self.base_prompt = prompt
        self.cutoff = cutoff
        self.feedback = feedback

    def validate_training_stage(self, stage):
        if stage not in ('validity', 'shaping', 'qualification'):
            raise ValueError(f'Unknown docking reward stage: {stage}')

    def initial_history(self, stage, seed, size):
        raise ValueError('The docking curriculum uses empty histories')

    def prompt(self, stage, history, evaluation=False):
        return self.base_prompt + ''.join(self.feedback(row) for row in history)

    def score_batch(self, responses, histories, stage):
        scored, _ = self.docking.score([{'raw': row['raw_output'], 'truncated': row['truncated']} for row in responses])
        for row, history in zip(scored, histories, strict=True):
            key = row.get('canonical')
            row['repeat'] = bool(key and any(prior.get('canonical') == key for prior in history))
            score = row['score']
            qualifies = score is not None and score <= self.cutoff
            if score is None or row['repeat']:
                reward = 0.0
            elif stage == 'validity':
                reward = 1.0
            elif stage == 'shaping':
                reward = 0.1 + 0.9 * exp(-max(0.0, score - self.cutoff) / 2.0)
            else:
                reward = float(qualifies)
            row.update(reward=reward, hit=qualifies)
        return scored

    def episode_summary(self, rows, initial):
        result = measure([rows], self.cutoff)
        return {**result, 'validity_rate': result['scored'] / result['attempts']}


class Rollouts:
    def __init__(self, policy, verifier, reference, prompt, *, batcher=None):
        from run_kras_docking_followup import feedback

        self.policy = policy
        self.docking = batcher or DockingBatcher(verifier, reference['connectivity'])
        self.prompt = prompt
        self.feedback = feedback

    def collect(self, count, depth, seed, cutoff, bonus=0.0, *, history_horizon=None, family_margin=0.5,
                before_scoring=None, after_step=None):
        chains = [[] for _ in range(count)]
        seen = [set() for _ in chains]
        families = [[] for _ in chains]
        timings = dict(generation_seconds=0.0, verifier_seconds=0.0, verifier_batches=0, new_verifier_inputs=0)
        batch_size = self.policy.settings['generation_batch']
        for step in range(1, depth + 1):
            started = perf_counter()
            start = ((step - 1) // history_horizon) * history_horizon if history_horizon else 0
            prompts = [self.prompt + ''.join(self.feedback(row) for row in chain[start:]) for chain in chains]
            responses = []
            for offset in range(0, count, batch_size):
                responses.extend(self.policy.sample(prompts[offset:offset + batch_size], seed + 1000 * step + offset))
            timings['generation_seconds'] += perf_counter() - started
            started = perf_counter()
            rows, n_inputs = self.docking.score(responses, before_scoring=before_scoring)
            timings['verifier_batches'] += bool(n_inputs)
            timings['new_verifier_inputs'] += n_inputs
            for chain, observed, near_family, row in zip(chains, seen, families, rows, strict=True):
                row['step'] = step
                key = row.get('canonical')
                row['repeat'] = key in observed
                if key:
                    observed.add(key)
                score = row['score']
                first = score is not None and not row['repeat'] and score <= cutoff + family_margin
                new_family = first and introduces_family(key, near_family, self.policy.settings['family_similarity'])
                if first:
                    near_family.append(key)
                row['task_reward'] = training_reward(score, cutoff, row['repeat'])
                row['new_near_family'] = new_family
                row['reward'] = row['task_reward'] + bonus * new_family
                chain.append(row)
            timings['verifier_seconds'] += perf_counter() - started
            if after_step is not None:
                after_step(step, chains, timings)
        return chains, timings


def measure(chains, cutoff):
    scored = [row for chain in chains for row in chain if row['score'] is not None]
    hits = [row for row in scored if row['score'] <= cutoff]
    return {
        'attempts': sum(map(len, chains)),
        'scored': len(scored),
        'hit_rollouts': sum(any(row['score'] is not None and row['score'] <= cutoff for row in chain) for chain in chains),
        'hit_scaffolds': len({row['scaffold'] for row in hits if row['scaffold']}),
        'unique_hits': len({row['canonical'] for row in hits}),
        'unique_scored': len({row['canonical'] for row in scored}),
        'best_score': min((row['score'] for row in scored), default=None),
        'repeats': sum(row['repeat'] for chain in chains for row in chain),
    }
