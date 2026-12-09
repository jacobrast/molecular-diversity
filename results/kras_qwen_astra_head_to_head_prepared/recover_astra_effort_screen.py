"""Recover the unfinished portion of the archived High/Ultra Boltz-2 panel."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from modal import FunctionCall

from astra_effort_sweep import BASELINE, HERE, SLOTS, lines
from head_to_head import GPU, app, archived, measure, read, save


RECOVERY_TIMEOUT = 540


def missing_batches(run):
    original = read(run / 'boltz-summary.json')
    manifest = read(run / 'boltz-manifest.json')
    return {i: batch for i, batch in enumerate(manifest['batches'], 1)
            if not batch.keys() <= original['scores'].keys()}


def record(run, batch, reply, call_id, app_id):
    expected = missing_batches(run)[batch]
    recovery = run / 'recovery/boltz'
    recovery.mkdir(parents=True, exist_ok=True)
    base = recovery / f'batch-{batch:02d}'
    with ZipFile(BytesIO(reply['bundle'])) as archive:
        assert archive.testzip() is None
        paths = archive.namelist()
        ids = {name.split('/')[0] for name in paths if name.endswith('.cif')}
        assert ids == expected.keys()
        scores = {}
        for name in expected:
            assert sum(p.startswith(f'{name}/') and p.endswith('.cif') for p in paths) == 5
            affinity = json.loads(archive.read(f'{name}/affinity_{name}.json'))
            probability = affinity['affinity_probability_binary']
            assert 0 <= probability <= 1
            scores[name] = probability
    with base.with_suffix('.zip').open('xb') as handle:
        handle.write(reply['bundle'])
    save(base.with_suffix('.json'), {'scores': scores, 'timing': reply['timing'],
                                     'call_id': call_id, 'app_id': app_id})
    print(f'Saved batch {batch} with {len(scores)} verified predictions.', flush=True)


@app.local_entrypoint()
def finish_batch(run_id: str, batch: int):
    run = HERE / 'runs' / run_id
    inputs = missing_batches(run)[batch]
    if not 1 <= len(inputs) <= 9 or (run / f'recovery/boltz/batch-{batch:02d}.zip').exists():
        raise ValueError('Expected one incomplete Boltz-2 batch of at most nine candidates')
    template = (HERE / '7RPZ_template_protein_only.cif').read_text()
    remote = archived.predict_shard.with_options(gpu=GPU, timeout=RECOVERY_TIMEOUT, retries=0,
                                                  max_containers=1, scaledown_window=2)
    call = remote.spawn(f'batch-{batch:02d}', inputs, template)
    save(run / f'recovery/launch-batch-{batch:02d}.json', {'app_id': app.app_id, 'call_id': call.object_id})
    try:
        reply = call.get(timeout=RECOVERY_TIMEOUT + 20)
    except BaseException:
        call.cancel(terminate_containers=True)
        raise
    record(run, batch, reply, call.object_id, app.app_id)


def finalize(run):
    launch = read(run / 'launch.json')
    plan = read(run / 'protocol.json')
    screen = read(run / 'boltz-summary.json')
    manifest = read(run / 'boltz-manifest.json')
    arms = plan['astra_effort_sweep']['efforts']
    recovery = run / 'recovery'
    combined = dict(screen['scores'])
    extra = {}
    for index, batch in missing_batches(run).items():
        receipt = read(recovery / f'boltz/batch-{index:02d}.json')
        assert receipt['scores'].keys() == batch.keys() and not (receipt['scores'].keys() & combined.keys())
        combined.update(receipt['scores'])
        extra[str(index)] = {k: receipt[k] for k in ('app_id', 'call_id')}
    assert combined.keys() == {k for batch in manifest['batches'] for k in batch}
    assert len(combined) == screen['expected']
    binder = {value['smiles']: combined[key] for key, value in manifest['identifiers'].items()}
    chains = {arm: [[] for _ in range(SLOTS)] for arm in arms}
    failures = {arm: 0 for arm in arms}
    for event in lines(run / 'astra_rollouts.jsonl'):
        for arm in arms:
            for chain, row in zip(chains[arm], event['arms'][arm], strict=True):
                chain.append(row)
                failures[arm] += 'generation_error' in row
    requests = {arm: sum(len(chain) for chain in chains[arm]) for arm in arms}
    assert requests == {arm: 1024 for arm in arms}
    nominees = manifest['nominations']
    result = {'status': 'complete', 'requests': requests, 'transport_errors': failures,
              'new_arms': {arm: measure(chains[arm], nominees[arm], binder) for arm in arms},
              'archived_arms': read(BASELINE.parent / 'summary.json')['models'],
              'controls': {k: combined[k] for k in plan['controls']},
              'recovery': {'original_app': launch['app_id'], 'batches': extra}}
    save(recovery / 'boltz-summary.json', {'status': 'complete', 'predictions': len(combined),
                                           'expected': screen['expected'], 'scores': combined})
    save(recovery / 'initial-progress.json', read(run / 'progress.json'))
    save(run / 'summary.json', result)
    save(run / 'progress.json', {'stage': 'complete', 'requests': requests, 'complexes': len(combined),
                                 'recovery': extra})
    print(f'Completed {len(combined)} Boltz-2 predictions across the original screen and recovery.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--completed-call')
    parser.add_argument('--batch', type=int)
    args = parser.parse_args()
    if args.completed_call:
        launch = read(args.run / 'launch.json')
        graph = FunctionCall.from_id(launch['boltz']).get_call_graph()
        assert any(child.function_call_id == args.completed_call and child.status.name == 'SUCCESS'
                   for parent in graph for child in parent.children)
        reply = FunctionCall.from_id(args.completed_call).get(timeout=20)
        record(args.run, args.batch, reply, args.completed_call, launch['app_id'])
    else:
        finalize(args.run)
