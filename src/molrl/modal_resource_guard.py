"""Count owned reservations, including preempted calls waiting for a worker."""
from pathlib import Path
import json

OWN_NAMES={'molrl-canonical-curriculum','molrl-canonical-continuation','molrl-dev-prompt-diagnostic','molrl-task-aware-curriculum'}


def reservations(state,apps):
    known=set(state.get('primary_apps',{}).values())|set(state.get('owned_gpu_apps',{}))
    active=[]
    for app in apps:
        tasks=int(app.get('tasks',0));registered=app['app_id'] in known
        if app['state']=='stopped':continue
        if registered:
            active.append(dict(app_id=app['app_id'],slots=max(1,tasks),reason='owned active or pending/preempted call'))
        elif app.get('description') in OWN_NAMES and tasks>0:
            active.append(dict(app_id=app['app_id'],slots=tasks,reason='unregistered own worker'))
    missing=known-{a['app_id'] for a in apps}
    # Never interpret a missing provider inventory entry as a free reservation.
    for app_id in missing:
        active.append(dict(app_id=app_id,slots=1,reason='owned app absent from inventory; verify before launching'))
    return active


def require_capacity(root,apps):
    state=json.loads((Path(root)/'CURRENT_STUDY_STATE.json').read_text())
    occupied=reservations(state,apps)
    if sum(a['slots'] for a in occupied)>=2:
        raise RuntimeError('Both OWN A10 reservations occupied, including pending/preempted calls; no new GPU launched.')
    return occupied


def register(root,app_id,call_id,role):
    if not app_id:raise ValueError('Cannot register an unknown app id')
    path=Path(root)/'CURRENT_STUDY_STATE.json';state=json.loads(path.read_text())
    state.setdefault('owned_gpu_apps',{})[app_id]=dict(call_id=call_id,role=role)
    temp=path.with_name(path.name+'.resource-update');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(path)
