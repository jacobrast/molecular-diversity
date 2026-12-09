"""One A10, forty-minute bounded sequential text→SMILES curriculum pilot."""
from datetime import datetime, timezone
import json
from pathlib import Path
import modal
from molrl.string_curriculum import prepare, RUN_NAME
from molrl.model_cache import MOUNT_PATH, VOLUME_NAME, checkpoint_directory

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/sequential_string_curriculum_20261117_v2'
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.8.0',index_url='https://download.pytorch.org/whl/cu128')
       .pip_install('transformers==4.57.6','rdkit==2026.3.3','PyYAML==6.0.3')
       .pip_install('peft==0.17.1','accelerate==1.10.1').add_local_python_source('molrl'))
cache=modal.Volume.from_name(VOLUME_NAME)
checkpoints=modal.Volume.from_name('molrl-ppo-checkpoints')
app=modal.App('molrl-sequential-string-curriculum')


@app.function(image=image,gpu='A10',cpu=(2,2),memory=(16384,16384),timeout=2400,max_containers=1,scaledown_window=2,
              volumes={MOUNT_PATH:cache.read_only(),'/ppo-checkpoints':checkpoints})
def train(protocol):
    from molrl.string_curriculum_train import run
    root=Path('/ppo-checkpoints')/RUN_NAME;root.mkdir(parents=True,exist_ok=True)
    path=root/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol)+'\n')
    completed=root/'completed.json'
    if completed.exists():return json.loads(completed.read_text())
    if (datetime.fromisoformat(protocol['deadline_utc'])-datetime.now(timezone.utc)).total_seconds()<120:
        return {'status':'deadline too close; no model loaded'}
    model=checkpoint_directory(protocol['model'],protocol['revision'])
    if not (model/'.molrl-ready').is_file():raise RuntimeError('Cached model required; no downloads allowed.')
    def publish(event):
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        checkpoints.commit()
    summary=run(protocol,model,root,publish)
    result={k:summary[k] for k in ['status','elapsed_seconds','phases','gpu']}
    completed.write_text(json.dumps(result)+'\n');checkpoints.commit()
    print('STRING CURRICULUM FINISHED',json.dumps(result),flush=True)
    return result


@app.local_entrypoint()
def main():
    from hashlib import sha256
    previous=ROOT/'results/sequential_string_curriculum_20261117_v1/protocol.json'
    deadline=json.loads(previous.read_text())['deadline_utc'] if previous.exists() else None
    p=prepare(ROOT,OUT,deadline_utc=deadline)
    assert all(sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in p['source_sha256'].items())
    remaining=int((datetime.fromisoformat(p['deadline_utc'])-datetime.now(timezone.utc)).total_seconds())-10
    if remaining<300:raise RuntimeError('Expired or insufficient pilot window; no GPU launched.')
    call=train.with_options(timeout=min(2400,remaining),max_containers=1).spawn(p)
    launch={'call_id':call.object_id,'deadline_utc':p['deadline_utc'],'timeout':min(2400,remaining),
            'remote_path':RUN_NAME,'volume':'molrl-ppo-checkpoints','max_a10_workers':1}
    (OUT/'launch.json').write_text(json.dumps(launch,indent=2)+'\n');print(launch)
