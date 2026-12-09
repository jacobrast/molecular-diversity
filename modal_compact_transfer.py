"""Prepared inference-only comparison of fixed endpoints under compact prompting.

Requires BOTH matched training seeds to finish and be fetched first. Importing
or preparing this module never downloads a model or launches a GPU.
"""
from copy import deepcopy
from datetime import datetime,timezone,timedelta
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import modal
from molrl.modal_resource_guard import require_capacity,register
from molrl.model_cache import MOUNT_PATH,VOLUME_NAME,checkpoint_directory

ROOT=Path(__file__).resolve().parent
FIXED=ROOT/'results/canonical_curriculum_20261117_v2_continued'
TRAINED=ROOT/'results/task_aware_curriculum_20261118_v1'
CONTROL=ROOT/'results/compact_task_only_20261118_v1'
OUT=ROOT/'results/compact_transfer_20261118_v1'
RUN_NAME='compact-transfer-20261118-v1'
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.8.0',index_url='https://download.pytorch.org/whl/cu128')
       .pip_install('transformers==4.57.6','rdkit==2026.3.3','PyYAML==6.0.3')
       .pip_install('peft==0.17.1','accelerate==1.10.1').add_local_python_source('molrl'))
volume=modal.Volume.from_name('molrl-ppo-checkpoints');cache=modal.Volume.from_name(VOLUME_NAME)
app=modal.App('molrl-compact-transfer')


def read(path):return json.loads(path.read_text())


def source(folder,namespace,label,phase,update,model,revision):
    from safetensors.torch import load_file
    from molrl.string_curriculum_train import fingerprint
    root=folder/f'seed-{label}';summary=root/'training_summary.json'
    if not summary.exists() or read(summary)['status']!='complete':
        raise RuntimeError('All fixed endpoints must COMPLETE across both seeds and be fetched before preparing this inference-only comparison.')
    saved=read(summary)['phases'][phase]
    if saved['updates']!=update:raise RuntimeError('Only the fixed final checkpoint is allowed.')
    adapter=root/'adapters'/phase/f'update-{update:02d}'/'adapter_model.safetensors'
    if not adapter.exists():raise RuntimeError('Fetch all final adapters before preparing; no GPU launched.')
    config=read(adapter.with_name('adapter_config.json'))
    assert config['base_model_name_or_path']==model and config['revision']==revision
    assert fingerprint(load_file(adapter))==saved['final_hash']
    return dict(remote=f'/ppo-checkpoints/{namespace}/seed-{label}/adapters/{phase}/update-{update:02d}',
                sha256=sha256(adapter.read_bytes()).hexdigest(),fingerprint=saved['final_hash'])


def prepare():
    path=OUT/'protocol.json'
    if path.exists():return read(path)
    new=read(TRAINED/'protocol.json');old=read(FIXED/'protocol.json');control=read(CONTROL/'protocol.json')
    assert new['model']==old['model'] and new['revision']==old['revision'] and new['tasks']==old['tasks']
    assert control['matched_reference']['protocol_sha256']==sha256((TRAINED/'protocol.json').read_bytes()).hexdigest()
    for key in ['settings','model','revision','initialization_seed','expected_initial_hash','training_seeds','evaluation_seed','tasks','prompt_variant','source_smiles']:
        assert control[key]==new[key],key
    sources={}
    for label in ['A','B']:
        sources[label]={
            'old_direct22':source(FIXED,old['run_name'],label,'qualifying_direct',22,new['model'],new['revision']),
            'new_staged18':source(TRAINED,new['run_name'],label,'staged',18,new['model'],new['revision']),
            'new_direct18':source(TRAINED,new['run_name'],label,'direct',18,new['model'],new['revision']),
            'task_only18':source(CONTROL,control['run_name'],label,'task_only',18,new['model'],new['revision'])}
    upstream=new['source_smiles'];common=dict(remote=upstream['remote_directory'],sha256=upstream['sha256'],fingerprint=upstream['adapter_fingerprint'])
    for label in sources:sources[label]['smiles8']=common
    now=datetime.now(timezone.utc);deadline=min(now+timedelta(minutes=40),datetime(2026,11,18,13,25,tzinfo=timezone.utc))
    if (deadline-now).total_seconds()<1800:raise RuntimeError('Insufficient inference-only window; no GPU launched.')
    jobs=lambda family:[dict(name=family+'__'+t['id'],stage='qual_'+t['id']) for t in new['tasks']]
    families=['smiles8','old_direct22','new_staged18','new_direct18','task_only18']
    p=dict(run_name=RUN_NAME,created_at_utc=now.isoformat(),deadline_utc=deadline.isoformat(),
           model=new['model'],revision=new['revision'],initialization_seed=new['initialization_seed'],
           expected_initial_hash=new['expected_initial_hash'],training_seeds={'A':8091100,'B':8091300},evaluation_seed=80970000,
           settings=new['settings'],tasks=new['tasks'],prompt_variant='compact',baseline_evaluations=jobs('pretrained'),
           phases=[dict(name=f,stage='qualified',reset=True,updates=0,checkpoints=[],evaluation_plan={'0':jobs(f)},
                        adapter_paths={s:sources[s][f]['remote'] for s in sources},
                        adapter_hashes={s:sources[s][f]['sha256'] for s in sources},
                        expected_fingerprints={s:sources[s][f]['fingerprint'] for s in sources}) for f in families],
           attempt_budget=dict(training=0,evaluation_per_seed=2880,evaluation_both_seeds=5760),
           source_training_protocol_sha256=dict(old_fixed=sha256((FIXED/'protocol.json').read_bytes()).hexdigest(),
                                                new_matched=sha256((TRAINED/'protocol.json').read_bytes()).hexdigest(),
                                                task_only=sha256((CONTROL/'protocol.json').read_bytes()).hexdigest()),
           training_budget_per_policy=dict(pretrained=0,smiles8=640,old_direct22=1760,new_staged18=3520,new_direct18=3520,task_only18=3520),
           comparison='Same compact assessment prompt, original tasks, full scored20-attempt histories, decoding and fresh assessment seeds. No gradient updates. Earlier direct22 transfers from a different training prompt. Training budgets differ across studies; new_staged18,new_direct18 and task_only18 have matched training budgets.',
           selection='All fixed final endpoints are included; no held-out checkpoint selection. Dev/heldout tasks reported separately. Two downstream seeds share one upstream SMILES adapter. Baseline/source use common configured sampler seeds across workers; not eight independently initialized draws.',
           source_adapters=sources,compute=dict(max_this_thread_a10_workers=2,hard_timeout_seconds=2400),source_sha256={},task_files_sha256={})
    files=['modal_compact_transfer.py','analyze_compact_transfer.py','src/molrl/modal_resource_guard.py','src/molrl/task_aware_curriculum.py',
           'src/molrl/task_aware_analysis.py','src/molrl/prompt_diagnostic.py','src/molrl/canonical_curriculum.py',
           'src/molrl/canonical_curriculum_analysis.py','src/molrl/string_curriculum_train.py','src/molrl/string_curriculum.py',
           'src/molrl/chem.py','src/molrl/tasks.py']
    p['source_sha256']={f:sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    p['task_files_sha256']={f:sha256((ROOT/f).read_bytes()).hexdigest() for f in ['configs/tasks_train.yaml','configs/tasks_eval.yaml']}
    OUT.mkdir(parents=True,exist_ok=True)
    for f in files+list(p['task_files_sha256']):
        target=OUT/'frozen_source'/f;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/f).read_bytes())
    path.write_text(json.dumps(p,indent=2)+'\n');return p


@app.function(image=image,gpu='A10',cpu=(2,2),memory=(16384,16384),timeout=2400,max_containers=1,scaledown_window=2,
              volumes={'/ppo-checkpoints':volume,MOUNT_PATH:cache.read_only()})
def evaluate_seed(label,p):
    from molrl.task_aware_curriculum import TaskAwareAPI
    from molrl.string_curriculum_train import run
    protocol=deepcopy(p);protocol['seed']=p['training_seeds'][label]
    for phase in protocol['phases']:
        assert phase['updates']==0
        phase['adapter_path']=phase['adapter_paths'][label];phase['adapter_file_sha256']=phase['adapter_hashes'][label]
    root=Path('/ppo-checkpoints')/RUN_NAME/f'seed-{label}';root.mkdir(parents=True,exist_ok=True)
    path=root/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:path.write_text(json.dumps(protocol)+'\n')
    if (root/'completed.json').exists():return read(root/'completed.json')
    model=checkpoint_directory(p['model'],p['revision'])
    if not (model/'.molrl-ready').is_file():raise RuntimeError('Cached pinned weights required; no download.')
    def publish(event):
        if event['kind']=='update':raise RuntimeError('Inference-only comparison must never update weights.')
        with (root/'events.jsonl').open('a') as stream:stream.write(json.dumps(event,allow_nan=False)+'\n')
        volume.commit()
    result=run(protocol,model,root,publish,task_api=TaskAwareAPI(protocol))
    for name,phase in result['phases'].items():
        assert phase['updates']==0 and phase['phase_initial_hash']==phase['final_hash']==p['source_adapters'][label][name]['fingerprint']
    summary={k:result[k] for k in ['status','phases','gpu','elapsed_seconds']}
    (root/'completed.json').write_text(json.dumps(summary)+'\n');volume.commit();return summary


@app.local_entrypoint()
def main(seed_label:str):
    if seed_label not in ['A','B']:raise ValueError('Use A or B')
    apps=json.loads(subprocess.check_output([str(ROOT/'.venv/bin/modal'),'app','list','--json'],text=True))
    require_capacity(ROOT,apps);p=prepare();launch=OUT/f'launch-{seed_label}.json'
    if launch.exists():raise RuntimeError('Already launched; inspect the recorded call before any retry.')
    assert all(sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in p['source_sha256'].items())
    remaining=int((datetime.fromisoformat(p['deadline_utc'])-datetime.now(timezone.utc)).total_seconds())-10
    if remaining<1800:raise RuntimeError('Less than30minutes remain; no GPU launched.')
    register(ROOT,app.app_id,None,'compact_transfer_'+seed_label+'_reserved')
    call=evaluate_seed.with_options(timeout=min(2400,remaining)).spawn(seed_label,p)
    record=dict(seed=seed_label,app_id=app.app_id,call_id=call.object_id,deadline_utc=p['deadline_utc'],timeout=min(2400,remaining))
    launch.write_text(json.dumps(record,indent=2)+'\n');register(ROOT,app.app_id,call.object_id,'compact_transfer_'+seed_label)
    print(record,flush=True)
