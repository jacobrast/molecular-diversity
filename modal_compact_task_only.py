"""Matched task-only control for the frozen compact-prompt direct18 arm.

Prepared separately; never changes the active curriculum/direct workers.
"""
from copy import deepcopy
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import modal
from molrl.modal_resource_guard import require_capacity,register
from molrl.model_cache import MOUNT_PATH,VOLUME_NAME,checkpoint_directory

ROOT=Path(__file__).resolve().parent
REFERENCE=ROOT/'results/task_aware_curriculum_20261118_v1'
OUT=ROOT/'results/compact_task_only_20261118_v1'
RUN_NAME='compact-task-only-20261118-v1'
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.8.0',index_url='https://download.pytorch.org/whl/cu128')
       .pip_install('transformers==4.57.6','rdkit==2026.3.3','PyYAML==6.0.3')
       .pip_install('peft==0.17.1','accelerate==1.10.1').add_local_python_source('molrl'))
volume=modal.Volume.from_name('molrl-ppo-checkpoints');cache=modal.Volume.from_name(VOLUME_NAME)
app=modal.App('molrl-compact-task-only')


def prepare():
    from molrl.task_aware_curriculum import TaskAwareAPI
    path=OUT/'protocol.json'
    if path.exists():return json.loads(path.read_text())
    old=json.loads((REFERENCE/'protocol.json').read_text());now=datetime.now(timezone.utc)
    if (datetime.fromisoformat(old['deadline_utc'])-now).total_seconds()<7200:
        raise RuntimeError('Less than2hours remain before the fixed cutoff; no task-only GPU launched.')
    assert all(sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in old['source_sha256'].items())
    p=deepcopy(old);dev=[t for t in p['tasks'] if t['split']=='development'];source=p['source_smiles']
    def jobs(name,all_tasks=False):
        return [dict(name=name+'__'+t['id'],stage='qual_'+t['id']) for t in (p['tasks'] if all_tasks else dev)]
    phase=dict(name='task_only',stage='qualified',reset=True,adapter_path=source['remote_directory'],
               adapter_file_sha256=source['sha256'],training_stages=['task_'+t['id'] for t in dev]*6,
               updates=18,checkpoints=[3,6,12,18],evaluation_plan={'0':jobs('smiles_initial',True),
               **{str(k):jobs('task_only'+str(k),k==18) for k in [3,6,12,18]}})
    p.update(run_name=RUN_NAME,created_at_utc=now.isoformat(),phases=[phase],
             reward='Task-only: +1 EVERY qualifying molecule, including repeats;0 otherwise. No novelty bonus. Original constraints, prompt and all other settings match the existing direct18 arm.',
             comparisons='Compare task_only3/6/12/18 with direct3/6/12/18 in task-aware-curriculum-20261118-v1. Same sourceSMILES8,18updates,8episodes/update,160attempts/update,training seeds,assessment seeds,prompt,optimizer and parser. Only training reward differs. GPU model/sampling may differ across provider allocations; report metadata and both seeds.',
             matched_reference=dict(protocol_path=str((REFERENCE/'protocol.json').relative_to(ROOT)),
                                    protocol_sha256=sha256((REFERENCE/'protocol.json').read_bytes()).hexdigest(),policy='direct18'),
             attempt_budget=dict(training_per_arm_per_seed=2880,training_all_arms_and_seeds=5760,
                                 evaluation_per_seed=2160,evaluation_all_seeds=4320,
                                 saved_adapter_checkpoints_all_seeds=8,shared_upstream_training_attempts=640),
             compute=dict(max_this_thread_a10_workers=2,hard_timeout_seconds=10800))
    extra=['modal_compact_task_only.py','analyze_compact_task_only.py']
    p['source_sha256'].update({f:sha256((ROOT/f).read_bytes()).hexdigest() for f in extra})
    for key in ['settings','model','revision','initialization_seed','expected_initial_hash','training_seeds','evaluation_seed','tasks','prompt_variant','source_smiles']:
        assert p[key]==old[key],key
    api=TaskAwareAPI(p)
    for stage in phase['training_stages']:api.validate_training_stage(stage)
    OUT.mkdir(parents=True,exist_ok=True)
    for f in list(p['source_sha256'])+list(p['task_files_sha256']):
        target=OUT/'frozen_source'/f;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/f).read_bytes())
    path.write_text(json.dumps(p,indent=2)+'\n');return p


@app.function(image=image,gpu='A10',cpu=(2,2),memory=(16384,16384),timeout=10800,max_containers=1,scaledown_window=2,
              volumes={'/ppo-checkpoints':volume,MOUNT_PATH:cache.read_only()})
def run_seed(label,p):
    from molrl.task_aware_curriculum import TaskAwareAPI
    from molrl.string_curriculum_train import run
    protocol=dict(p,seed=p['training_seeds'][label]);root=Path('/ppo-checkpoints')/RUN_NAME/f'seed-{label}'
    root.mkdir(parents=True,exist_ok=True);path=root/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol)+'\n')
    if (root/'completed.json').exists():return json.loads((root/'completed.json').read_text())
    model=checkpoint_directory(p['model'],p['revision'])
    if not (model/'.molrl-ready').is_file():raise RuntimeError('Cached pinned model required; no downloads.')
    def publish(event):
        with (root/'events.jsonl').open('a') as stream:stream.write(json.dumps(event,allow_nan=False)+'\n')
        volume.commit()
    result=run(protocol,model,root,publish,task_api=TaskAwareAPI(protocol))
    summary={k:result[k] for k in ['status','phases','gpu','elapsed_seconds']}
    (root/'completed.json').write_text(json.dumps(summary)+'\n');volume.commit();return summary


@app.local_entrypoint()
def main(seed_label:str):
    if seed_label not in ['A','B']:raise ValueError('Use A or B')
    apps=json.loads(subprocess.check_output([str(ROOT/'.venv/bin/modal'),'app','list','--json'],text=True))
    require_capacity(ROOT,apps);p=prepare();launch=OUT/f'launch-{seed_label}.json'
    if launch.exists():raise RuntimeError('Seed already has a launch record; inspect before retrying.')
    assert all(sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in p['source_sha256'].items())
    remaining=int((datetime.fromisoformat(p['deadline_utc'])-datetime.now(timezone.utc)).total_seconds())-10
    if remaining<7200:raise RuntimeError('Insufficient2hour window for full matched control; no GPU launched.')
    register(ROOT,app.app_id,None,'compact_task_only_'+seed_label+'_reserved')
    call=run_seed.with_options(timeout=min(10800,remaining)).spawn(seed_label,p)
    record=dict(seed=seed_label,app_id=app.app_id,call_id=call.object_id,deadline_utc=p['deadline_utc'],timeout=min(10800,remaining))
    launch.write_text(json.dumps(record,indent=2)+'\n');register(ROOT,app.app_id,call.object_id,'compact_task_only_'+seed_label)
    print(record,flush=True)
