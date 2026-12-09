"""Two task-aware A10 arms per downstream seed, with a bounded frozen protocol."""
from datetime import datetime,timezone,timedelta
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import modal
from molrl.modal_resource_guard import require_capacity,register
from molrl.model_cache import MOUNT_PATH,VOLUME_NAME,checkpoint_directory
from molrl.task_aware_curriculum import TaskAwareAPI,schedule

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/task_aware_curriculum_20261118_v1'
RUN_NAME='task-aware-curriculum-20261118-v1'
OWN_APP_NAMES={'molrl-canonical-curriculum','molrl-canonical-continuation','molrl-dev-prompt-diagnostic','molrl-task-aware-curriculum'}
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.8.0',index_url='https://download.pytorch.org/whl/cu128')
       .pip_install('transformers==4.57.6','rdkit==2026.3.3','PyYAML==6.0.3')
       .pip_install('peft==0.17.1','accelerate==1.10.1').add_local_python_source('molrl'))
cache=modal.Volume.from_name(VOLUME_NAME);volume=modal.Volume.from_name('molrl-ppo-checkpoints')
app=modal.App('molrl-task-aware-curriculum')


def prepare():
    path=OUT/'protocol.json'
    if path.exists():return json.loads(path.read_text())
    prior=ROOT/'results/task_prompt_diagnostic_20261118_v1'
    selection=json.loads((prior/'selection.json').read_text())
    diagnostic=json.loads((prior/'comparison.json').read_text())
    probe_protocol=json.loads((prior/'protocol.json').read_text())
    assert diagnostic['status']=='complete' and diagnostic['attempts_audited']==probe_protocol['attempts_planned']
    assert selection['heldout_used'] is False
    old=json.loads((ROOT/'results/canonical_curriculum_20261117_v2/protocol.json').read_text())
    now=datetime.now(timezone.utc);deadline=min(now+timedelta(hours=6),datetime(2026,11,18,13,25,tzinfo=timezone.utc))
    if (deadline-now).total_seconds()<16200:raise RuntimeError('Insufficient bounded follow-up time; no GPU launched.')
    settings=dict(old['settings'],episodes_per_update=8)
    tasks=old['tasks'];dev=[t for t in tasks if t['split']=='development'];ids=[t['id'] for t in dev]
    def jobs(name,all_tasks=False):
        return [dict(name=name+'__'+t['id'],stage='qual_'+t['id']) for t in (tasks if all_tasks else dev)]
    source=old['source_smiles']
    phases=[]
    for name,staged in [('staged',True),('direct',False)]:
        plan={'0':jobs('smiles_initial',True)}
        plan.update({str(k):jobs(name+str(k),k==18) for k in [3,6,12,18]})
        phases.append(dict(name=name,stage='qualified',reset=True,adapter_path=source['remote_directory'],
                           adapter_file_sha256=source['sha256'],training_stages=schedule(ids,staged),updates=18,
                           checkpoints=[3,6,12,18],evaluation_plan=plan))
    p=dict(run_name=RUN_NAME,created_at_utc=now.isoformat(),deadline_utc=deadline.isoformat(),
           report_due_utc='2026-11-18T14:00:00+00:00',model=old['model'],revision=old['revision'],
           initialization_seed=old['initialization_seed'],expected_initial_hash=old['expected_initial_hash'],
           training_seeds={'A':8081100,'B':8081300},evaluation_seed=80870000,
           settings=settings,tasks=tasks,prompt_variant=selection['selected_variant'],
           baseline_evaluations=jobs('pretrained',True),phases=phases,source_smiles=source,
           prompt_selection=dict(path=str((prior/'selection.json').relative_to(ROOT)),
                                 sha256=sha256((prior/'selection.json').read_bytes()).hexdigest(),
                                 diagnostic_protocol_sha256=sha256((prior/'protocol.json').read_bytes()).hexdigest(),
                                 rule=selection['rule'],development_ranking=selection['ranking']),
           prompt='Original physicochemical constraints and complete scored raw history, identical across reward stages and training/evaluation. Prompt selected only on development diagnostic.',
           reward='staged:3 updates first-seen valid canonical,3 first-seen valid times(.1+.9 exp(-normalized constraint violation)),12 first-seen qualifying canonical; direct:18 first-seen qualifying canonical. Invalids and repeats0. No separate task reward, entropy bonus or KL.',
           evaluation='Every checkpoint uses exactly20 attempts in four fixed-seed episodes per task. Dev at3/6/12/18; historical heldout at pretrained/source/final18 only. Invalid/missing/repeat/off-spec attempts consume budget. Original hard bounds and unrounded descriptors always define qualification.',
           comparisons='Same source SMILES8 adapter,18 new updates,8 episodes/update,160 attempts/update,2880 downstream training attempts/arm/seed. Staged has12 strict-target updates versus18 for direct. Attempts are matched, not token counts, wall time or target-only exposure.',
           attempt_budget=dict(training_per_arm_per_seed=2880,training_all_arms_and_seeds=11520,
                               evaluation_per_seed=3360,evaluation_all_seeds=6720,
                               saved_adapter_checkpoints_all_seeds=16,
                               shared_upstream_training_attempts=source['prior_training_attempts']),
           compute=dict(max_this_thread_a10_workers=2,hard_timeout_seconds=21600),
           limitations=['Two downstream seeds share one previously selected upstream SMILES adapter.',
                        'Prompt is selected on a separate fixed development diagnostic; dev scores are not untouched test results.',
                        'Historical heldout tasks have appeared in prior studies; no heldout checkpoint selection in this experiment.',
                        'Molecular identity includes acyclic, stereo, isotope and charge distinctions; no salt/tautomer normalization or therapeutic claim.',
                        'A10 and A10G sampler traces need not be bitwise-identical despite configured common seeds.',
                        'Soft shaping is training reward only, not evidence of original constraint satisfaction.'],
           source_sha256={},task_files_sha256={})
    sources=['src/molrl/modal_resource_guard.py','src/molrl/task_aware_analysis.py','src/molrl/task_aware_curriculum.py','src/molrl/prompt_diagnostic.py','src/molrl/canonical_curriculum.py',
             'src/molrl/canonical_curriculum_analysis.py','src/molrl/string_curriculum_train.py','src/molrl/string_curriculum.py',
             'src/molrl/chem.py','src/molrl/tasks.py','modal_task_aware_curriculum.py']
    p['source_sha256']={n:sha256((ROOT/n).read_bytes()).hexdigest() for n in sources}
    p['task_files_sha256']={n:sha256((ROOT/n).read_bytes()).hexdigest() for n in ['configs/tasks_train.yaml','configs/tasks_eval.yaml']}
    api=TaskAwareAPI(p)
    for phase in phases:
        for stage in phase['training_stages']:api.validate_training_stage(stage)
    OUT.mkdir(parents=True,exist_ok=True)
    for n in sources+list(p['task_files_sha256']):
        target=OUT/'frozen_source'/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/n).read_bytes())
    path.write_text(json.dumps(p,indent=2)+'\n');return p


@app.function(image=image,gpu='A10',cpu=(2,2),memory=(16384,16384),timeout=21600,max_containers=1,scaledown_window=2,
              volumes={MOUNT_PATH:cache.read_only(),'/ppo-checkpoints':volume})
def run_seed(label,p):
    from molrl.string_curriculum_train import run
    from molrl.task_aware_curriculum import TaskAwareAPI
    root=Path('/ppo-checkpoints')/RUN_NAME/f'seed-{label}';root.mkdir(parents=True,exist_ok=True)
    protocol=dict(p,seed=p['training_seeds'][label]);path=root/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol)+'\n')
    if (root/'completed.json').exists():return json.loads((root/'completed.json').read_text())
    model=checkpoint_directory(p['model'],p['revision'])
    if not (model/'.molrl-ready').is_file():raise RuntimeError('Cached pinned model required; no downloads.')
    def publish(event):
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        volume.commit()
    result=run(protocol,model,root,publish,task_api=TaskAwareAPI(protocol))
    summary={k:result[k] for k in ['status','phases','gpu','elapsed_seconds']}
    (root/'completed.json').write_text(json.dumps(summary)+'\n');volume.commit();return summary


@app.local_entrypoint()
def main(seed_label:str):
    if seed_label not in ['A','B']:raise ValueError('Use seed A or B')
    listing=subprocess.run([str(ROOT/'.venv/bin/modal'),'app','list','--json'],capture_output=True,text=True,check=True)
    apps=json.loads(listing.stdout)
    require_capacity(ROOT,apps)
    p=prepare();launch_file=OUT/f'launch-{seed_label}.json'
    if launch_file.exists():
        raise RuntimeError('Seed has a launch record: inspect its call first. Archive a verified failed record before resuming; never duplicate a running seed.')
    assert all(sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in p['source_sha256'].items())
    remaining=int((datetime.fromisoformat(p['deadline_utc'])-datetime.now(timezone.utc)).total_seconds())-10
    if remaining<16200:raise RuntimeError('Less than4.5hours remain for this full matched seed; no worker launched.')
    call=run_seed.with_options(timeout=min(21600,remaining)).spawn(seed_label,p)
    record=dict(seed_label=seed_label,call_id=call.object_id,deadline_utc=p['deadline_utc'],timeout=min(21600,remaining))
    launch_file.write_text(json.dumps(record,indent=2)+'\n')
    register(ROOT,app.app_id,call.object_id,'task_aware_seed_'+seed_label)
    print(record)
