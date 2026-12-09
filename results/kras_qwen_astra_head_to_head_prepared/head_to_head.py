"""Run the fixed-budget KRAS Qwen/Astra benchmark and persist its evidence."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import modal

import run_boltz2_panel as archived
from modal_kras_curriculum import CHECKPOINTS, IMAGE, digest
from molrl.model_cache import MOUNT_PATH, VOLUME_NAME
from select_panel import nominate, pool


HERE = Path(__file__).resolve().parent
WORKSPACE = (HERE / '../..').resolve()
GPU = 'A100-40GB'
QWEN_SECONDS = 1250
ASTRA_SECONDS = 44 * 60
DOCKING_TIMEOUT = 120
BOLTZ_SECONDS = 29 * 60
ROOT = Path('/ppo-checkpoints/kras_qwen_astra_head_to_head')
app = modal.App('kras-qwen-astra-head-to-head').include(archived.app)
pilot_image = IMAGE.add_local_python_source('select_panel', 'run_boltz2', 'run_boltz2_panel',
                                           'modal_kras_full_curriculum', 'modal_kras_curriculum')
volumes = {MOUNT_PATH: modal.Volume.from_name(VOLUME_NAME).read_only(), '/ppo-checkpoints': CHECKPOINTS}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def append(path, value):
    with path.open('a', buffering=1) as handle:
        handle.write(json.dumps(value, allow_nan=False)+'\n')


def progress(folder, stage, **fields):
    event = {'stage': stage, **fields}
    save(folder/'progress.json', event)
    print(json.dumps(event, allow_nan=False), flush=True)


def protocol():
    plan = read(HERE/'protocol.json')
    source = WORKSPACE/'results/kras_full_curriculum/kras-unidock-a100-recovery-v1'
    weights = source/'remote/seed-A/diversity/adapter/adapter_model.safetensors'
    assert digest(weights) == plan['model_arms']['qwen']['adapter']['sha256']
    cfg = read(source/'protocol.json')
    plan['model_arms']['qwen']['settings'] = cfg['branch_settings']
    plan['model_arms']['qwen']['adapter_path'] = (
        '/ppo-checkpoints/kras_full_curriculum/kras-unidock-a100-recovery-v1/seed-A/diversity/adapter')
    plan['model_arms']['qwen']['evaluation_seed'] = 23112026
    plan['model_arms']['astra']['speed'] = 'standard'
    plan['model_arms']['astra']['request_cap'] = 1024
    plan['model_arms']['astra']['attempt_timeout_seconds'] = 100
    plan['resource_guards_seconds'] = {'qwen':QWEN_SECONDS,'astra_phase':ASTRA_SECONDS,
                                       'boltz_phase':BOLTZ_SECONDS}
    plan['modal_budget_usd'] = 6
    assert 16==plan['rollouts_per_model'] and 64==plan['proposals_per_rollout']
    return plan


@app.cls(image=pilot_image, gpu=GPU, cpu=4, memory=8192, timeout=DOCKING_TIMEOUT,
         retries=0, max_containers=1, scaledown_window=25)
class SharedFastVerifier:
    @modal.enter()
    def enter(self):
        from modal_kras_full_curriculum import load_verifier

        self.engine, self.ref = load_verifier()

    @modal.method()
    def reference(self):
        return self.ref

    @modal.method()
    def score(self, choices):
        return self.engine.score(choices)


@app.function(image=pilot_image, gpu=GPU, cpu=4, memory=16384, timeout=QWEN_SECONDS,
              retries=0, max_containers=1, scaledown_window=2, volumes=volumes)
def generate_qwen(plan, run_id):
    import torch
    from peft import get_peft_model_state_dict
    from modal_kras_full_curriculum import load_policy, load_verifier, release_cached_cuda_memory
    from molrl.kras_curriculum import Rollouts
    from molrl.model_cache import checkpoint_directory
    from molrl.string_curriculum_train import fingerprint

    started = monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = plan['model_arms']['qwen']
    adapter = Path(cfg['adapter_path'])
    if digest(adapter/'adapter_model.safetensors') != cfg['adapter']['sha256']:
        raise RuntimeError('Unexpected Qwen source adapter')
    model = checkpoint_directory(cfg['model'], cfg['revision'])
    if not (model/'.molrl-ready').is_file():
        raise RuntimeError('Pinned Qwen snapshot missing')
    verifier, ref = load_verifier()
    policy = load_policy(model, adapter, cfg['settings'])
    if fingerprint(get_peft_model_state_dict(policy.model)) != cfg['adapter']['fingerprint']:
        raise RuntimeError('Loaded Qwen policy differs from the recorded adapter')
    run = ROOT/run_id/'qwen'
    run.mkdir(parents=True, exist_ok=False)
    sampler = Rollouts(policy, verifier, ref, plan['prompt'])

    def checkpoint(step, chains, timing):
        if step % 8 == 0:
            save(run/'progress.json', {'step':step,'attempted':16*step,'timings':timing})
            CHECKPOINTS.commit()
            print(f'Qwen finished {step}/64 proposals per rollout', flush=True)

    chains, timing = sampler.collect(16, 64, cfg['evaluation_seed'],
        plan['boltz_selection']['fast_cutoff_inclusive'], before_scoring=release_cached_cuda_memory,
        after_step=checkpoint)
    result = {'chains': chains, 'timings': timing, 'reference': ref, 'elapsed_seconds':monotonic()-started}
    save(run/'rollouts.json', result)
    CHECKPOINTS.commit()
    return result


def astra_request(prompt, cwd, cfg):
    cmd = ['codex','exec','-m',cfg['model'],'-c','model_reasoning_effort="low"',
           '-c','web_search="disabled"','--disable','shell_tool','--disable','fast_mode',
           '--disable','ultrafast_mode','--ephemeral','--json','--ignore-user-config',
           '--skip-git-repo-check','--sandbox','read-only','-C',cwd,'-']
    try:
        outcome = subprocess.run(cmd, input=prompt+'\n', text=True, capture_output=True,
                                 timeout=cfg['attempt_timeout_seconds'])
        events = [json.loads(line) for line in outcome.stdout.splitlines() if line.strip()]
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        return {'raw':'','usage':{},'generation_error':type(error).__name__}
    items = [row['item'] for row in events if row.get('type')=='item.completed']
    final = [item['text'] for item in items if item['type']=='agent_message']
    usage = next((row['usage'] for row in events if row.get('type')=='turn.completed'), {})
    unexpected = {item['type'] for item in items} - {'agent_message','reasoning','error'}
    fallback = re.search(r'(fall(?:ing)? back|switch(?:ing|ed)?)[^\n]{0,100}\bmodel\b', outcome.stderr, re.I)
    if outcome.returncode or not final or not usage or unexpected or fallback:
        return {'raw':'','usage':usage,'generation_error':'Astra failed to return one tool-free completion',
                'transport_detail':outcome.stderr[-850:], 'unexpected':sorted(unexpected)}
    return {'raw':final[-1],'usage':usage}


def classify_round(chains, generations, ref, cache, grader):
    from run_kras_docking_followup import classify

    pending = {}
    rows = []
    for index, (chain, generation) in enumerate(zip(chains,generations,strict=True)):
        row = {'step':len(chain)+1,'rollout':index,'score':None,**generation}
        if row.get('generation_error'):
            row['error'] = 'generation transport failure'
        else:
            row.update(classify(row['raw'],ref['connectivity']))
        if key := row.get('canonical'):
            row['repeat'] = any(past.get('canonical')==key for past in chain)
            if 'error' not in row and key not in cache:
                pending[key] = None
        rows.append(row)
    if pending:
        results = grader.score.remote(list(pending))
        if results.keys()!=pending.keys():
            raise RuntimeError('Uni-Dock did not score the requested Astra batch')
        for key, outcome in results.items():
            val = outcome['runs'][0] if 'runs' in outcome else outcome
            if 'score' not in val and not str(val.get('error','')).startswith('ligand prep:'):
                raise RuntimeError(f'Uni-Dock failed for Astra: {val.get("error")}')
            cache[key] = {k:v for k,v in val.items() if k!='seed'}
    for row in rows:
        if 'error' not in row:
            row.update(cache[row['canonical']])
        row.setdefault('repeat',False)
    return rows


def prepare_boltz(plan, chains):
    source = WORKSPACE/'results/kras_boltz2_qwen_20261121_prepared/runs/qwen-unidock-boltz2-overnight-v3/frozen_source'
    old = read(source/'panel.json')
    template = (HERE/'7RPZ_template_protein_only.cif').read_text()
    if sha256(template.encode()).hexdigest()!=plan['boltz_template_sha256'] or old['scorer']!=plan['boltz_settings']:
        raise RuntimeError('Boltz-2 configuration differs from the frozen screen')
    nominations = {arm:nominate(rows,plan['boltz_selection']['fast_cutoff_inclusive']) for arm,rows in chains.items()}
    selected = pool(nominations)
    controls = {key:cfg for batch in old['batches'] for key,cfg in batch.items() if key in plan['controls']}
    configs = {}
    identifiers = {}
    for i, (smiles, sources) in enumerate(selected.items(),1):
        key = f'ligand_{i:03d}'
        config = deepcopy(controls['mrtx1133'])
        config['sequences'][1]['ligand']['smiles'] = smiles
        configs[key] = config
        identifiers[key] = {'smiles':smiles,'nominating_rollouts':sources}
    payload = dict(sorted({**configs,**controls}.items()))
    if len(payload)>plan['max_boltz_complexes'] or len(controls)!=6:
        raise RuntimeError('Unexpected Boltz-2 nomination budget')
    # Nine ligands per batch keeps even 70 predictions to four batches per A100.
    entries=list(payload.items())
    return nominations,identifiers,[dict(entries[i:i+9]) for i in range(0,len(entries),9)],template


@app.function(image=pilot_image, cpu=.125, memory=1024, timeout=BOLTZ_SECONDS+20, retries=0,
              max_containers=1, scaledown_window=2, volumes={'/ppo-checkpoints':CHECKPOINTS})
def boltz_panel(batches, template, run_id):
    from modal.exception import TimeoutError as ModalTimeout

    folder=ROOT/run_id/'boltz'
    folder.mkdir(parents=True,exist_ok=False)
    started=monotonic()
    end=started+BOLTZ_SECONDS
    settings=archived.predict_shard.with_options(gpu=GPU)
    todo=iter(enumerate(batches,1))
    pending={}
    all_scores, errors={}, {}

    def next_batch():
        remaining = end-monotonic()
        if remaining < 90:
            return
        if entry:=next(todo,None):
            i,batch=entry
            pending[i]=(batch,settings.spawn(f'batch-{i:02d}',batch,template))

    next_batch()
    next_batch()
    while pending:
        i=next(iter(pending))
        batch,call=pending.pop(i)
        remaining=end-monotonic()
        try:
            if remaining<=0:
                call.cancel()
                raise TimeoutError('Boltz-2 budget window elapsed')
            reply=call.get(timeout=remaining)
            archive=reply['bundle']
            with ZipFile(BytesIO(archive)) as zipped:
                scores={}
                for name in batch:
                    affinity=json.loads(zipped.read(f'{name}/affinity_{name}.json'))
                    probability=affinity['affinity_probability_binary']
                    if not 0<=probability<=1:
                        raise RuntimeError('Invalid Boltz-2 binder score')
                    scores[name]=probability
            draft=folder/f'batch-{i:02d}.zip.tmp'
            draft.write_bytes(archive)
            draft.replace(folder/f'batch-{i:02d}.zip')
            save(folder/f'batch-{i:02d}.json', {'scores':scores,'timing':reply['timing'],'call_id':call.object_id})
            all_scores.update(scores)
            CHECKPOINTS.commit()
            print(f'Boltz-2 saved {len(all_scores)} predictions',flush=True)
        except (ModalTimeout, TimeoutError) as error:
            if remaining>0:
                call.cancel()
            errors[str(i)] = str(error) or 'Boltz-2 budget window elapsed'
        except Exception as error:
            errors[str(i)] = f'{type(error).__name__}: {error}'
        next_batch()
    expected=sum(map(len,batches))
    result={'status':'complete' if len(all_scores)==expected and not errors else 'partial',
            'predictions':len(all_scores),'expected':expected,'scores':all_scores,
            'errors':errors,'elapsed_seconds':monotonic()-started}
    save(folder/'summary.json',result)
    CHECKPOINTS.commit()
    return result


def measure(chains, nominees, binder):
    qualified={row['canonical']:row['scaffold'] for chain in chains for row in chain
               if row['score'] is not None and row['score']<=-9}
    unique={smiles for selected in nominees.values() for smiles in selected}
    scores=[binder[s] for s in unique]
    return {'proposals':sum(map(len,chains)), 'rollouts':len(chains),
            'scored_proposals':sum(row['score'] is not None for chain in chains for row in chain),
            'rollouts_with_fast_hit':sum(any(r['score'] is not None and r['score']<=-9 for r in chain) for chain in chains),
            'distinct_fast_hit_molecules':len(qualified),
            'distinct_fast_hit_scaffolds':len(set(filter(None,qualified.values()))),
            'nominated_rollouts':len(nominees),'distinct_screened':len(unique),
            'boltz_hit_rollouts':sum(any(binder[s]>=.5 for s in selected) for selected in nominees.values()),
            'distinct_boltz_hits':sum(p>=.5 for p in scores),
            'best_binder':max(scores,default=None),'median_binder':median(scores) if scores else None,
            'invalid_and_unscored':dict(Counter(row['error'] for chain in chains for row in chain if 'error' in row))}


@app.local_entrypoint()
def run(run_id: str, reuse_first_from: str = ''):
    from run_kras_docking_followup import feedback

    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,49}',run_id):
        raise ValueError('Choose a fresh run ID')
    plan=protocol()
    first=None
    if reuse_first_from:
        old=HERE/'runs'/reuse_first_from
        original=read(old/'protocol.json')
        first=read(old/'astra-first-receipt.json')
        if (original['prompt'] != plan['prompt'] or
                original['model_arms']['astra'].get('cli_version') is None or
                any(original['model_arms']['astra'].get(key) != value
                    for key,value in plan['model_arms']['astra'].items()) or
                (old/'astra_requests.jsonl').read_text().splitlines() !=
                ['{"request": 1, "step": 1, "rollout": 0}'] or
                'generation_error' in first or not first.get('usage')):
            raise RuntimeError('Cannot safely reuse the first Astra request')
    output=HERE/'runs'/run_id
    output.mkdir(parents=True,exist_ok=False)
    plan['model_arms']['astra']['cli_version']=subprocess.check_output(
        ['codex','--version'],text=True,stderr=subprocess.DEVNULL,timeout=10).strip()
    if reuse_first_from and plan['model_arms']['astra']['cli_version'] != original['model_arms']['astra']['cli_version']:
        raise RuntimeError('Astra CLI version changed between runs')
    save(output/'protocol.json',plan)
    files=['head_to_head.py','select_panel.py','protocol.json','run_boltz2.py','run_boltz2_panel.py',
           '7RPZ_template_protein_only.cif']
    save(output/'source_hashes.json',{name:digest(HERE/name) for name in files})
    launch={'app_id':app.app_id,'remote':str(ROOT/run_id)}
    if reuse_first_from:
        launch['first_request_from']=reuse_first_from
    save(output/'launch.json',launch)
    counts=0
    qwen=None
    qwen_collected=False
    cfg=plan['model_arms']['astra']

    def allocate(step, indexes):
        nonlocal counts
        keys=list(indexes)
        if counts+len(keys)>cfg['request_cap']:
            raise RuntimeError('Astra request budget exhausted')
        for index in keys:
            append(output/'astra_requests.jsonl',{'request':counts+1,'step':step,'rollout':index})
            counts+=1

    try:
        progress(output,'astra-access-check',requests=0)
        astra=[[] for _ in range(16)]
        cache={}
        with TemporaryDirectory(prefix='astra-kras-empty-') as cwd, ThreadPoolExecutor(max_workers=16) as executor:
            # Count the availability probe as the first proposal of the benchmark.
            allocate(1,[0])
            if first is None:
                first=astra_request(plan['prompt'],cwd,cfg)
            save(output/'astra-first-receipt.json',first)
            if first.get('generation_error'):
                raise RuntimeError(f'Astra first request failed: {first.get("transport_detail", first["generation_error"])}')
            phase_start=monotonic()
            qwen=generate_qwen.spawn(plan,run_id)
            launch['qwen']=qwen.object_id
            save(output/'launch.json',launch)
            verifier=SharedFastVerifier()
            ref=verifier.reference.remote()
            errors=0
            for step in range(1,65):
                if monotonic()+cfg['attempt_timeout_seconds']>=phase_start+ASTRA_SECONDS:
                    raise TimeoutError('Astra phase reached the approved Modal time envelope')
                prompts=[plan['prompt']+''.join(feedback(row) for row in chain) for chain in astra]
                start=1 if step==1 else 0
                allocate(step,range(start,16))
                generations=([first] if step==1 else [])+list(executor.map(
                    lambda p: astra_request(p,cwd,cfg),prompts[start:]))
                append(output/'astra_generations.jsonl', {'step':step,'generations':generations})
                failed=sum(bool(x.get('generation_error')) for x in generations)
                errors+=failed
                if failed>=4:
                    detail=next(result for result in generations if result.get('generation_error'))
                    raise RuntimeError(f'Stopped after {failed} Astra failures in one round: {detail.get("transport_detail",detail["generation_error"])}')
                if monotonic()>=phase_start+ASTRA_SECONDS:
                    raise TimeoutError('Astra phase reached the approved Modal time envelope')
                rows=classify_round(astra,generations,ref,cache,verifier)
                for chain,row in zip(astra,rows,strict=True):
                    chain.append(row)
                append(output/'astra_rollouts.jsonl',{'step':step,'rows':rows})
                progress(output,'generating',astra_steps=step,requests=counts,astra_transport_errors=errors,
                         astra_unique_scored=sum('score' in row for row in cache.values()))
            assert counts==1024
            save(output/'astra-provenance.json',{'reference':ref,'elapsed_seconds':monotonic()-phase_start})
        q=qwen.get()
        qwen_collected=True
        if ('A100' not in ref['gpu'] or 'A100' not in q['reference']['gpu'] or
                q['reference']['canonical']!=ref['canonical'] or abs(q['reference']['score']-ref['score'])>.05):
            raise RuntimeError('The two Uni-Dock verifier controls did not agree')
        save(output/'qwen-provenance.json', {k:v for k,v in q.items() if k!='chains'})
        chains={'qwen':q['chains'],'astra':astra}
        if any(len(rows)!=16 or any(len(c)!=64 for c in rows) for rows in chains.values()):
            raise RuntimeError('Incomplete proposal budget')
        nom,ids,batches,template=prepare_boltz(plan,chains)
        save(output/'boltz-manifest.json',{'nominations':nom,'identifiers':ids,'batches':batches})
        progress(output,'screening',requests=counts,complexes=sum(map(len,batches)))
        call=boltz_panel.spawn(batches,template,run_id)
        launch['boltz']=call.object_id
        save(output/'launch.json',launch)
        screened=call.get()
        save(output/'boltz-summary.json',screened)
        if screened['status']!='complete':
            raise RuntimeError('Boltz-2 stopped within the approved envelope with some predictions missing')
        binder={v['smiles']:screened['scores'][key] for key,v in ids.items()}
        usage=Counter()
        for chain in astra:
            for row in chain:
                usage.update({k:v for k,v in row['usage'].items() if isinstance(v,int)})
        result={'status':'complete','requests':counts,'astra_usage':dict(usage),
                'astra_transport_errors':errors,'screened_complexes':screened['predictions'],
                'models':{arm:measure(rows,nom[arm],binder) for arm,rows in chains.items()},
                'controls':{key:screened['scores'][key] for key in plan['controls']}}
        save(output/'summary.json',result)
        progress(output,'complete',requests=counts,complexes=screened['predictions'])
    except Exception as error:
        if qwen is not None and not qwen_collected:
            try:
                qwen.cancel()
            except Exception as cancel_error:
                print(f'Qwen cancel receipt unavailable: {cancel_error}',flush=True)
        progress(output,'failed',requests=counts,error=f'{type(error).__name__}: {error}'[-900:])
        raise


if __name__=='__main__':
    print(json.dumps(protocol(),indent=2))
