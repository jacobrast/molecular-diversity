"""Continue the recorded High and Ultra pilot under the matched benchmark protocol."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from astra_effort_pilot import BASELINE, generate
from head_to_head import (BOLTZ_SECONDS, GPU, HERE, ROOT, app, append, boltz_panel, classify_round, digest,
                          measure, pilot_image, prepare_boltz, progress, read, save)


DOCK_DEADLINE = 90
DEPTH = 64
SLOTS = 16
MODAL_BUDGET_USD = 7


@app.function(image=pilot_image.add_local_python_source('head_to_head', 'astra_effort_pilot'),
              gpu=GPU, cpu=4, memory=8192, timeout=75, retries=0, scaledown_window=2,
              max_containers=1)
def grade_pair(chains, generations, caches, reference):
    from modal_kras_full_curriculum import load_verifier

    engine, ref = load_verifier()
    if 'A100' not in ref['gpu'] or ref['canonical'] != reference['canonical'] or abs(ref['score'] - reference['score']) > .05:
        raise RuntimeError('The A100 docking reference did not match the recorded Qwen baseline')
    # Keep ligand batches and caches separate by arm, as in the original Astra run.
    adapter = SimpleNamespace(score=SimpleNamespace(remote=engine.score))
    rows = {arm: classify_round(history, generations[arm], ref, caches[arm], adapter)
            for arm, history in chains.items()}
    return rows, caches, ref


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_pilot(path):
    pilot = read(path / 'protocol.json')
    arms = pilot['efforts']
    baseline = BASELINE.read_bytes()
    plan = json.loads(baseline)
    if (arms not in [['high', 'ultra'], ['high', 'max']] or pilot['speed'] != 'standard' or
            pilot['baseline_sha256'] != sha256(baseline).hexdigest() or
            pilot['model'] != plan['model_arms']['astra']['model'] or
            plan['rollouts_per_model'] != SLOTS or plan['proposals_per_rollout'] != DEPTH):
        raise ValueError('Pilot and frozen benchmark protocols differ')
    ledger = lines(path / 'requests.jsonl')
    rows = lines(path / 'generations.jsonl')
    expected = [(arm, index) for arm in arms for index in range(SLOTS)]
    if ([(r['effort'], r['rollout']) for r in ledger] != expected or any(r['step'] != 1 for r in ledger) or
            [(r['effort'], r['rollout']) for r in rows] != expected or
            any('generation_error' in r or not r['usage'] or not r['raw'] for r in rows)):
        raise ValueError('Pilot requires a complete first round, with every request accounted for')
    inputs = {arm: [{k: v for k, v in row.items() if k not in {'effort', 'rollout'}}
                    for row in rows if row['effort'] == arm] for arm in arms}
    return plan, pilot, ledger, inputs


@app.local_entrypoint()
def continue_efforts(run_id: str, pilot_id: str):
    from run_kras_docking_followup import feedback

    for name in (run_id, pilot_id):
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,49}', name):
            raise ValueError('Run IDs use lowercase letters, digits, underscores or hyphens')
    pilot_path = HERE / 'runs' / pilot_id
    plan, pilot, ledger, first_round = load_pilot(pilot_path)
    version = subprocess.check_output(['codex', '--version'], text=True, timeout=10).strip()
    if version != pilot['codex_version']:
        raise RuntimeError('The Codex CLI version changed after the pilot')
    arms = pilot['efforts']
    folder = HERE / 'runs' / run_id
    folder.mkdir(exist_ok=False)
    ref = read(BASELINE.parent / 'qwen-provenance.json')['reference']
    source = {str(path.relative_to(HERE)): digest(path) for path in [BASELINE, BASELINE.parent / 'summary.json',
              pilot_path / 'protocol.json', pilot_path / 'requests.jsonl', pilot_path / 'generations.jsonl',
              Path(__file__).resolve(), HERE / 'astra_effort_pilot.py', HERE / 'head_to_head.py', HERE / 'select_panel.py']}
    astracfg = plan['model_arms']['astra']
    settings = {arm: {**astracfg, 'reasoning_effort': arm, 'attempt_timeout_seconds': pilot['timeout_seconds']}
                for arm in arms}
    save(folder / 'protocol.json', {**plan, 'status': 'running', 'model_arms': settings,
                                    'modal_budget_usd': MODAL_BUDGET_USD,
                                    'resource_guards_seconds': {'dock_call': DOCK_DEADLINE, 'boltz': BOLTZ_SECONDS},
                                    'astra_effort_sweep': pilot, 'historical_baseline': BASELINE.parent.name,
                                    'pilot_run': pilot_id, 'source_sha256': source})
    launch = {'app_id': app.app_id, 'remote': str(ROOT / run_id)}
    save(folder / 'launch.json', launch)
    counts = Counter(r['effort'] for r in ledger)
    for row in ledger:
        append(folder / 'astra_requests.jsonl', row)
    chains = {arm: [[] for _ in range(SLOTS)] for arm in arms}
    caches = {arm: {} for arm in arms}
    failures = Counter()
    progress(folder, 'grading_pilot', requests=dict(counts))

    def score_round(generations):
        started = monotonic()
        call = grade_pair.spawn(chains, generations, caches, ref)
        append(folder / 'docking_calls.jsonl', {'call_id': call.object_id})
        try:
            return call.get(timeout=max(0, DOCK_DEADLINE - (monotonic() - started)))
        except BaseException:
            call.cancel(terminate_containers=True)
            raise

    try:
        with TemporaryDirectory(prefix='astra-kras-empty-') as cwd, ThreadPoolExecutor(max_workers=SLOTS) as pool:
            for step in range(1, DEPTH + 1):
                if step == 1:
                    generations = first_round
                else:
                    jobs = {arm: [] for arm in arms}
                    for index in range(SLOTS):
                        for arm in arms:
                            if counts[arm] >= SLOTS * DEPTH:
                                raise RuntimeError(f'{arm} reached its request cap')
                            append(folder / 'astra_requests.jsonl', {'effort': arm, 'step': step, 'rollout': index})
                            counts[arm] += 1
                            prompt = plan['prompt'] + ''.join(feedback(row) for row in chains[arm][index])
                            jobs[arm].append(pool.submit(generate, pilot['model'], arm, prompt, cwd))
                    generations = {arm: [job.result() for job in jobs[arm]] for arm in arms}
                append(folder / 'astra_generations.jsonl', {'step': step, 'arms': generations})
                for arm in arms:
                    failed = sum('generation_error' in row for row in generations[arm])
                    failures[arm] += failed
                    if failed >= 4:
                        raise RuntimeError(f'{arm} returned {failed} request failures at step {step}')
                rows, caches, reference = score_round(generations)
                append(folder / 'astra_rollouts.jsonl', {'step': step, 'arms': rows, 'reference': reference})
                for arm in arms:
                    for chain, row in zip(chains[arm], rows[arm], strict=True):
                        chain.append(row)
                progress(folder, 'generating', round=step, requests=dict(counts), failures=dict(failures))

        nominees, ids, batches, template = prepare_boltz(plan, chains)
        save(folder / 'boltz-manifest.json', {'nominations': nominees, 'identifiers': ids, 'batches': batches})
        progress(folder, 'screening', requests=dict(counts), complexes=sum(map(len, batches)))
        call = boltz_panel.spawn(batches, template, run_id)
        launch['boltz'] = call.object_id
        save(folder / 'launch.json', launch)
        screened = call.get()
        save(folder / 'boltz-summary.json', screened)
        if screened['status'] != 'complete':
            raise RuntimeError('Boltz-2 returned a partial screen')
        binder = {v['smiles']: screened['scores'][name] for name, v in ids.items()}
        current = {a: measure(chains[a], nominees[a], binder) for a in arms}
        prior = read(BASELINE.parent / 'summary.json')['models']
        save(folder / 'summary.json', {'status': 'complete', 'requests': dict(counts),
             'transport_errors': dict(failures), 'new_arms': current, 'archived_arms': prior,
             'controls': {k: screened['scores'][k] for k in plan['controls']}})
        progress(folder, 'complete', requests=dict(counts), complexes=screened['predictions'])
    except Exception as error:
        progress(folder, 'failed', requests=dict(counts), error=f'{type(error).__name__}: {error}')
        raise
