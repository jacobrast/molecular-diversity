"""Verified execution-window extension for trusted, copied local checkpoints.

Scientific settings, weights, optimizer, scaler and recorded updates cannot change.
The original checkpoint must be preserved by the caller in its old namespace.
"""
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json

EXECUTION_KEYS={'run_name','deadline_utc','execution_continuation','source_sha256'}
CONTINUATION_SOURCE='modal_canonical_continuation.py'


def assert_extension(old,new):
    old_core={k:v for k,v in old.items() if k not in EXECUTION_KEYS}
    new_core={k:v for k,v in new.items() if k not in EXECUTION_KEYS}
    if old_core!=new_core:raise ValueError('Continuation changed scientific configuration')
    if old['run_name']==new['run_name']:raise ValueError('Use a separate continuation namespace')
    end=datetime.fromisoformat(new['deadline_utc'])
    if not datetime.fromisoformat(old['deadline_utc'])<end<=datetime.fromisoformat(new['execution_continuation']['authorized_until_utc']):
        raise ValueError('Extension must stay within the authorized window')
    prior=old['source_sha256'];current=new['source_sha256']
    if any(current.get(k)!=v for k,v in prior.items()):raise ValueError('Original frozen source changed')
    if set(current)-set(prior)!={CONTINUATION_SOURCE,'src/molrl/checkpoint_continuation.py','src/molrl/modal_resource_guard.py'}:
        raise ValueError('Only the explicit continuation runner and verification helper may be added')


def state_signature(checkpoint):
    import torch
    h=sha256()
    def visit(value):
        if isinstance(value,torch.Tensor):
            h.update(b'tensor');h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(value,dict):
            h.update(b'dict{')
            for key in sorted(value,key=lambda k:(type(k).__name__,repr(k))):visit(key);visit(value[key])
            h.update(b'}')
        elif isinstance(value,(list,tuple)):
            h.update(type(value).__name__.encode()+b'[')
            for item in value:visit(item)
            h.update(b']')
        elif value is None or isinstance(value,(str,int,float,bool)):
            h.update(type(value).__name__.encode()+b':'+json.dumps(value,allow_nan=False).encode()+b';')
        else:raise TypeError(f'Unexpected checkpoint value type: {type(value).__name__}')
    visit({k:v for k,v in checkpoint.items() if k!='protocol'})
    return h.hexdigest()


def rewrite_copied_checkpoint(path,old,new):
    import torch
    assert_extension(old,new);path=Path(path)
    before_file=sha256(path.read_bytes()).hexdigest()
    state=torch.load(path,map_location='cpu',weights_only=False)
    # The original launcher can retain dataclass constraint tuples in its
    # checkpoint, while protocol.json necessarily records them as JSON arrays.
    # Accept only exact JSON equivalence; every value and field still must match.
    normalized_protocol=json.loads(json.dumps(state['protocol'],allow_nan=False))
    if normalized_protocol!=old:raise ValueError('Checkpoint does not match its original protocol')
    container_normalization=state['protocol']!=old
    signature=state_signature(state);updates=len(state['updates'])
    state['protocol']=deepcopy(new)
    temp=path.with_name(path.name+'.continuing')
    torch.save(state,temp);del state
    restored=torch.load(temp,map_location='cpu',weights_only=False)
    if state_signature(restored)!=signature:raise ValueError('Non-protocol state changed during continuation')
    if restored['protocol']!=new:raise ValueError('Amended protocol failed round-trip verification')
    temp.replace(path)
    return dict(file=path.name,original_file_sha256=before_file,continued_file_sha256=sha256(path.read_bytes()).hexdigest(),
                unchanged_nonprotocol_state_sha256=signature,committed_updates=updates,
                original_protocol_json_container_normalization=container_normalization)
