"""Verify a completed head-to-head from the recorded proposal and screening receipts."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

from head_to_head import HERE, measure, prepare_boltz, read, save


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(run):
    plan = read(run / 'protocol.json')
    summary = read(run / 'summary.json')
    rollouts = plan['rollouts_per_model']
    steps = plan['proposals_per_rollout']
    assert summary['status'] == 'complete'

    for name, expected in read(run / 'source_hashes.json').items():
        with (HERE / name).open('rb') as source:
            assert file_digest(source, 'sha256').hexdigest() == expected, name

    ledger = read_lines(run / 'astra_requests.jsonl')
    expected_requests = [(step, i) for step in range(1, steps + 1) for i in range(rollouts)]
    assert [(row['step'], row['rollout']) for row in ledger] == expected_requests
    assert [row['request'] for row in ledger] == list(range(1, rollouts * steps + 1))
    assert len(ledger) == summary['requests'] == plan['model_arms']['astra']['request_cap']
    astra = [[] for _ in range(rollouts)]
    rounds = read_lines(run / 'astra_rollouts.jsonl')
    generations = read_lines(run / 'astra_generations.jsonl')
    usage = Counter()
    transport_errors = 0
    assert len(rounds) == len(generations) == steps
    assert generations[0]['generations'][0] == read(run / 'astra-first-receipt.json')
    for step, (round_, generation) in enumerate(zip(rounds, generations, strict=True), 1):
        assert round_['step'] == generation['step'] == step
        assert len(round_['rows']) == len(generation['generations']) == rollouts
        for index, (row, generated) in enumerate(zip(round_['rows'], generation['generations'], strict=True)):
            assert row['rollout'] == index and row['step'] == step
            assert all(row[key] == value for key, value in generated.items())
            usage.update(generated['usage'])
            transport_errors += bool(generated.get('generation_error'))
            astra[index].append(row)
    assert dict(usage) == summary['astra_usage']
    assert transport_errors == summary['astra_transport_errors']

    qwen_receipt = read(run / 'remote/qwen/rollouts.json')
    qwen = qwen_receipt.pop('chains')
    assert qwen_receipt == read(run / 'qwen-provenance.json')
    assert len(qwen) == rollouts
    assert all([row['step'] for row in chain] == list(range(1, steps + 1)) for chain in qwen)
    astra_receipt = read(run / 'astra-provenance.json')
    for arm_receipt in (qwen_receipt, astra_receipt):
        assert 'A100' in arm_receipt['reference']['gpu']
    assert qwen_receipt['reference']['canonical'] == astra_receipt['reference']['canonical']
    assert abs(qwen_receipt['reference']['score'] - astra_receipt['reference']['score']) < 0.05

    proposals = {'qwen': qwen, 'astra': astra}
    nominations, identifiers, panels, _ = prepare_boltz(plan, proposals)
    frozen_panel = read(run / 'boltz-manifest.json')
    assert json.loads(json.dumps(nominations)) == frozen_panel['nominations']
    assert json.loads(json.dumps(identifiers)) == frozen_panel['identifiers']
    assert panels == frozen_panel['batches']

    scores = {}
    checked_poses = 0
    boltz_cli_seconds = 0.0
    for number, panel in enumerate(panels, 1):
        base = run / f'remote/boltz/batch-{number:02d}'
        batch = read(base.with_suffix('.json'))
        assert panel.keys() == batch['scores'].keys()
        assert 'A100' in batch['timing']['gpu']
        boltz_cli_seconds += batch['timing']['cli_seconds']
        with ZipFile(base.with_suffix('.zip')) as bundle:
            names = bundle.namelist()
            assert bundle.testzip() is None
            for name in panel:
                affinity = json.loads(bundle.read(f'{name}/affinity_{name}.json'))
                pose_count = sum(path.startswith(f'{name}/') and path.endswith('.cif') for path in names)
                assert pose_count == 5
                checked_poses += pose_count
                assert affinity['affinity_probability_binary'] == batch['scores'][name]
                scores[name] = affinity['affinity_probability_binary']

    screen = read(run / 'boltz-summary.json')
    assert screen == read(run / 'remote/boltz/summary.json')
    assert scores == screen['scores']
    assert len(scores) == summary['screened_complexes'] == screen['expected']
    assert len(scores) <= plan['max_boltz_complexes']
    assert {key: scores[key] for key in plan['controls']} == summary['controls']
    binder = {value['smiles']: scores[key] for key, value in identifiers.items()}
    assert len(binder) == len(identifiers)
    assert {arm: measure(rows, nominations[arm], binder) for arm, rows in proposals.items()} == summary['models']

    verified = {
        'proposals_per_arm': len(ledger),
        'transport_errors': transport_errors,
        'screened_complexes': len(scores),
        'verified_structure_files': checked_poses,
        'distinct_candidates_shared_by_arms': sum(len({arm for arm, _ in value['nominating_rollouts']}) == 2
                                                  for value in identifiers.values()),
        'boltz_cli_gpu_seconds': boltz_cli_seconds,
        'qwen_worker_seconds': qwen_receipt['elapsed_seconds'],
        'astra_phase_elapsed_seconds': astra_receipt['elapsed_seconds'],
    }
    save(run / 'verification.json', verified)
    return verified


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(audit(parser.parse_args().run), indent=2))
