"""Reserve and record the first 16 proposals per Astra effort for the matched benchmark."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic


HERE = Path(__file__).resolve().parent
BASELINE = HERE / 'runs/qwen-astra-matched-v2/protocol.json'
PASSIVE_ITEMS = {'agent_message', 'reasoning', 'error'}
DELEGATION_ITEM = 'collab_agent_tool_call'


def command(model, effort, cwd):
    args = ['codex', 'exec', '-m', model, '-c', f'model_reasoning_effort="{effort}"',
            '-c', 'web_search="disabled"', '--disable', 'shell_tool', '--disable', 'fast_mode',
            '--disable', 'ultrafast_mode', '--ephemeral', '--json', '--ignore-user-config',
            '--skip-git-repo-check', '--sandbox', 'read-only', '-C', cwd]
    if effort == 'ultra':
        args.extend(['-c', 'agents.max_threads=1'])
    else:
        args.extend(['-c', 'agents.enabled=false', '--disable', 'multi_agent_v2'])
    return [*args, '-']


def receipt(events, stderr, returncode, effort):
    items = [event['item'] for event in events if event.get('type') == 'item.completed']
    final = [item['text'] for item in items if item['type'] == 'agent_message']
    usage = next((row['usage'] for row in events if row.get('type') == 'turn.completed'), {})
    tools = Counter(item['type'] for item in items if item['type'] not in PASSIVE_ITEMS)
    allowed = {DELEGATION_ITEM} if effort == 'ultra' else set()
    delegation = Counter(item.get('tool', 'unknown') for item in items if item['type'] == DELEGATION_ITEM)
    fallback = re.search(r'(fallback|fall(?:ing)? back|switch(?:ing|ed)?|downgrad\w*)[^\n]{0,120}'
                         r'(?:reasoning|effort|model|ultra|max)', stderr, re.I)
    row = {'raw': final[-1] if final else '', 'usage': usage, 'tools': dict(tools),
           'delegation_events': dict(delegation)}
    if returncode or not final or not usage or tools.keys() - allowed or fallback:
        row['generation_error'] = 'Astra did not return a completion under the requested settings'
        row['transport_detail'] = stderr[-850:]
    return row


def generate(model, effort, prompt, cwd):
    started = monotonic()
    try:
        result = subprocess.run(command(model, effort, cwd), input=prompt + '\n', text=True,
                                capture_output=True, timeout=180)
        events = [json.loads(text) for text in result.stdout.splitlines() if text.strip()]
        row = receipt(events, result.stderr, result.returncode, effort)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        row = {'raw': '', 'usage': {}, 'generation_error': type(error).__name__}
    return {**row, 'elapsed_seconds': monotonic() - started}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--second-effort', choices=['max', 'ultra'], default='ultra')
    parser.add_argument('--execute', action='store_true', help='Make the 32 real Astra requests')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,49}', args.run_id):
        parser.error('Choose a new run ID using lowercase letters, digits, underscores or hyphens')
    baseline = BASELINE.read_bytes()
    plan = json.loads(baseline)
    arms = ('high', args.second_effort)
    model = plan['model_arms']['astra']['model']
    slots = plan['rollouts_per_model']
    settings = {'baseline_sha256': sha256(baseline).hexdigest(), 'model': model, 'speed': 'standard',
                'efforts': arms, 'top_level_request_limit': slots * len(arms), 'timeout_seconds': 180,
                'purpose': 'Record step 1 and measure usage. No docking or Boltz-2 jobs.'}
    if not args.execute:
        print(json.dumps(settings, indent=2))
        return

    out = HERE / 'runs' / args.run_id
    out.mkdir(parents=False, exist_ok=False)
    version = subprocess.check_output(['codex', '--version'], text=True, timeout=10).strip()
    (out / 'protocol.json').write_text(json.dumps({**settings, 'codex_version': version}, indent=2) + '\n')
    summaries = {}
    with TemporaryDirectory(prefix='astra-kras-empty-') as cwd, ThreadPoolExecutor(max_workers=8) as pool:
        with (out / 'requests.jsonl').open('x', buffering=1) as ledger:
            with (out / 'generations.jsonl').open('x', buffering=1) as trace:
                def submit(effort, index):
                    key = {'effort': effort, 'step': 1, 'rollout': index}
                    ledger.write(json.dumps(key) + '\n')
                    return pool.submit(generate, model, effort, plan['prompt'], cwd)

                for effort in arms:
                    usage, delegation = Counter(), Counter()
                    first = submit(effort, 0).result()
                    trace.write(json.dumps({'effort': effort, 'rollout': 0, **first}) + '\n')
                    if first.get('generation_error'):
                        raise RuntimeError(f'{effort} failed its first request. See {trace.name}.')
                    pending = [submit(effort, i) for i in range(1, slots)]
                    results = [first]
                    for i, future in enumerate(pending, 1):
                        row = future.result()
                        trace.write(json.dumps({'effort': effort, 'rollout': i, **row}) + '\n')
                        results.append(row)
                    for row in results:
                        usage.update(row['usage'])
                        delegation.update(row.get('delegation_events', {}))
                    summaries[effort] = {'top_level_attempts': len(results), 'reported_usage': dict(usage),
                                         'failed': sum('generation_error' in row for row in results),
                                         'delegation_events': dict(delegation),
                                         'median_seconds': median(row['elapsed_seconds'] for row in results),
                                         'max_seconds': max(row['elapsed_seconds'] for row in results)}
                    print(json.dumps({effort: summaries[effort]}), flush=True)
    (out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')


if __name__ == '__main__':
    main()
