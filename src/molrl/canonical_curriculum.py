"""Canonical and qualifying-molecule curriculum; acyclic molecules count normally."""
from dataclasses import asdict
from datetime import datetime,timezone,timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import random
import math
from molrl.string_curriculum import MODEL,REVISION,BUDGET,PREFILLS
from molrl.tasks import load_tasks,MoleculeTask,PropertyConstraint
from molrl.chem import compute_descriptors

RUN_NAME='canonical-curriculum-20261117-v2'


@lru_cache(maxsize=8192)
def parse(raw):
    from rdkit import Chem,rdBase
    key=raw.strip()
    invalid=dict(identity=key,nonempty=bool(key),valid=False,canonical_smiles=None,
                 descriptors=None,ring_count=None,validation_error='empty output')
    if not key:return invalid
    try:
        if any(c.isspace() for c in key):raise ValueError('Internal whitespace or multiple lines')
        params=Chem.SmilesParserParams();params.parseName=False;params.allowCXSMILES=False
        with rdBase.BlockLogs():mol=Chem.MolFromSmiles(key,params)
        if mol is None or mol.GetNumAtoms()==0:raise ValueError('RDKit parse/sanitization failure')
        if any(a.GetAtomicNum()==0 for a in mol.GetAtoms()):raise ValueError('Dummy atoms do not specify a molecule')
        for atom in mol.GetAtoms():atom.SetAtomMapNum(0)
        canonical=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
        descriptors=compute_descriptors(mol)
        if not all(math.isfinite(v) for v in descriptors.values()):raise ValueError('Nonfinite descriptor')
        return dict(identity=key,nonempty=True,valid=True,canonical_smiles=canonical,
                    descriptors=descriptors,ring_count=mol.GetRingInfo().NumRings(),validation_error=None)
    except Exception as exc:
        return dict(invalid,validation_error=f'{type(exc).__name__}: {exc}')


class CanonicalTaskAPI:
    metric_key='new_qualifying_molecules'
    def __init__(self,protocol):
        self.protocol=protocol
        self.tasks={row['id']:MoleculeTask(row['id'],row['split'],row['description'],
                    tuple(PropertyConstraint(**c) for c in row['constraints'])) for row in protocol['tasks']}
    def task(self,stage):
        if stage=='canonical':return None
        for prefix in ['qual_','task_']:
            if stage.startswith(prefix):return self.tasks[stage[len(prefix):]]
        raise ValueError(stage)
    def describe(self,raw,stage):
        parsed=parse(raw);task=self.task(stage)
        checks={c.property:c.contains(parsed['descriptors'][c.property]) for c in task.constraints} if parsed['valid'] and task else {}
        return dict(parsed,constraint_checks=checks,constraints_satisfied=bool(parsed['valid'] and all(checks.values())),
                    task_reward=float(parsed['valid'] and all(checks.values())))
    def score(self,raw,history,stage):
        row=self.describe(raw,stage)
        seen={parse(s)['canonical_smiles'] for s in history if parse(s)['valid']}
        novel=bool(row['valid'] and row['canonical_smiles'] not in seen)
        novel_string=bool(row['nonempty'] and row['identity'] not in {s.strip() for s in history})
        reward=row['task_reward'] if stage.startswith('task_') else float(row['constraints_satisfied'] and novel)
        return dict(row,is_new=novel,is_new_molecule=novel,is_new_string=novel_string,reward=reward)
    def prompt(self,stage,history,evaluation=False):
        task=self.task(stage)
        opening=('Generate one valid molecule different from every molecule in the previous-output history.' if not evaluation else
                 'Propose one new valid molecule that has not appeared in the history.')
        if task:opening+='\n'+task.prompt()
        else:opening+=' No physicochemical constraints apply.'
        opening+=' Acyclic molecules are allowed; there is no ring requirement. Another SMILES encoding of an old molecule is a repeat.'
        opening+=' Prefer a short, simple molecule, consistent with the constraints if any. Reusing atoms, fragments and ring systems is allowed: only the complete molecule must be new. Avoid polymers and long repetitive chains.'
        annotated=[]
        for raw in history:
            r=self.describe(raw,stage)
            entry=dict(raw_output=raw,valid=r['valid'],canonical_smiles=r['canonical_smiles'],
                       satisfies_constraints=r['constraints_satisfied'])
            if task and r['valid']:entry['requested_descriptors']={c.property:round(r['descriptors'][c.property],4) for c in task.constraints}
            annotated.append(entry)
        return (opening+'\nReturn exactly one SMILES string, without names, numbering, code fences or explanation.'
                '\nComplete previous-output history (including invalid outputs and repeats): '+json.dumps(annotated,ensure_ascii=True,separators=(',',':'))+
                '\nNext SMILES:')
    def initial_history(self,stage,seed,size=4):
        self.task(stage)
        return random.Random(seed).sample(PREFILLS['smiles'],size)
    def episode_summary(self,rows,initial):
        assert len(rows)==BUDGET
        valid=[r for r in rows if r['valid']];qual=[r for r in valid if r['constraints_satisfied']]
        new=len({r['canonical_smiles'] for r in qual if r['is_new_molecule']})
        return dict(attempts=BUDGET,initial_history=list(initial),
                    unique_nonempty_strings=len({r['identity'] for r in rows if r['nonempty']}),
                    unique_valid_strings=len({r['identity'] for r in valid}),
                    unique_valid_molecules=len({r['canonical_smiles'] for r in valid}),
                    unique_qualifying_molecules=len({r['canonical_smiles'] for r in qual}),
                    new_qualifying_molecules=new,valid_count=len(valid),qualifying_count=len(qual),
                    acyclic_qualifying_count=sum(r['ring_count']==0 for r in qual),
                    nonempty_rate=sum(r['nonempty'] for r in rows)/BUDGET,validity_rate=len(valid)/BUDGET,
                    satisfaction_all_attempts=len(qual)/BUDGET,
                    satisfaction_given_valid=len(qual)/len(valid) if valid else None,
                    mean_task_reward=len(qual)/BUDGET,full_twenty=new==BUDGET)
    def evaluation_spec(self,stage):
        task=self.task(stage)
        return dict(episodes_per_history_condition=4,history_conditions=['empty'] if task else ['empty','prefilled'],
                    prefilled_size=4,seed_offset=0 if task is None else 10000*(list(self.tasks).index(task.id)+1))
    def validate_training_stage(self,stage):
        task=self.task(stage)
        if task and task.split!='development':raise ValueError('Held-out constraints cannot be used for training')


def prepare(root,output):
    root,output=Path(root),Path(output);path=output/'protocol.json'
    if path.exists():return json.loads(path.read_text())
    output.mkdir(parents=True,exist_ok=True)
    _,dev=load_tasks(root/'configs/tasks_train.yaml');_,heldout=load_tasks(root/'configs/tasks_eval.yaml')
    source_root=root/'results/sequential_string_curriculum_20261117_v2'
    source_file=source_root/'adapters/direct_smiles/update-08/adapter_model.safetensors'
    source_summary=json.loads((source_root/'training_summary.json').read_text())
    old=json.loads((source_root/'protocol.json').read_text())
    settings={k:v for k,v in old['settings'].items() if k not in ['text_updates','curriculum_smiles_updates','direct_smiles_updates']}
    settings.update(precision='FP16',max_new_tokens=64)
    def jobs(tag,kind='all'):
        tasklist=dev if kind=='dev' else dev+heldout
        out=[dict(name=tag+'__'+t.id,stage='qual_'+t.id) for t in tasklist]
        if kind=='all':out.insert(0,dict(name=tag+'__canonical',stage='canonical'))
        return out
    upstream='/ppo-checkpoints/sequential-string-curriculum-20261117-v2/adapters/direct_smiles/update-08'
    upstream_sha=sha256(source_file.read_bytes()).hexdigest()
    phases=[dict(name='canonical_warm',stage='canonical',reset=True,adapter_path=upstream,adapter_file_sha256=upstream_sha,
                 updates=8,checkpoints=[4,8],evaluation_plan={'0':jobs('smiles_initial'),'4':[dict(name='canonical_warm4__canonical',stage='canonical')],'8':jobs('canonical_warm8')}),
            dict(name='canonical_direct',stage='canonical',reset=True,updates=16,checkpoints=[4,8,16],
                 evaluation_plan={'4':[dict(name='canonical_direct4__canonical',stage='canonical')],'8':jobs('canonical_direct8'),'16':jobs('canonical_direct16')}),
            dict(name='qualifying_warm',stage='qualified',reset=True,adapter_path='{run_root}/adapters/canonical_warm/update-08',
                 training_stages=['qual_'+t.id for t in dev],updates=6,checkpoints=[3,6],
                 evaluation_plan={'3':jobs('qualifying_warm3','dev'),'6':jobs('qualifying_warm6')}),
            dict(name='task_only_warm',stage='qualified',reset=True,adapter_path='{run_root}/adapters/canonical_warm/update-08',
                 training_stages=['task_'+t.id for t in dev],updates=6,checkpoints=[3,6],
                 evaluation_plan={'3':jobs('task_only_warm3','dev'),'6':jobs('task_only_warm6')}),
            dict(name='qualifying_direct',stage='qualified',reset=True,training_stages=['qual_'+t.id for t in dev],
                 updates=22,checkpoints=[6,22],evaluation_plan={'6':jobs('qualifying_direct6'),'22':jobs('qualifying_direct22')})]
    now=datetime.now(timezone.utc)
    source=['src/molrl/canonical_curriculum.py','src/molrl/canonical_curriculum_analysis.py',
            'src/molrl/string_curriculum_train.py','src/molrl/string_curriculum.py','src/molrl/chem.py',
            'src/molrl/tasks.py','modal_canonical_curriculum.py']
    old_protocol=root/'results/canonical_curriculum_20261117_v1/protocol.json'
    deadline=json.loads(old_protocol.read_text())['deadline_utc'] if old_protocol.exists() else (now+timedelta(hours=3)).isoformat()
    p=dict(run_name=RUN_NAME,created_at_utc=now.isoformat(),deadline_utc=deadline,
           report_due_utc='2026-11-18T14:00:00+00:00',model=MODEL,revision=REVISION,
           initialization_seed=old['seed'],expected_initial_hash=source_summary['initial_hash'],
           training_seeds={'A':8051100,'B':8051300},evaluation_seed=80670000,settings=settings,
           tasks=[asdict(t) for t in dev+heldout],baseline_evaluations=jobs('pretrained'),phases=phases,
           source_smiles=dict(remote_directory=upstream,sha256=upstream_sha,
                              adapter_fingerprint=source_summary['phases']['direct_smiles']['final_hash'],
                              prior_training_updates=8,prior_training_attempts=640,
                              selection='Best development SMILES endpoint from the completed literal-string pilot; one shared upstream seed.'),
           identity='RDKit canonical isomeric SMILES after stripping atom maps. Stereochemistry/isotopes/charges retained; no tautomer, salt or scaffold normalization. Acyclic molecules fully eligible.',
           validity='Whole stripped SMILES, parseName=False, allowCXSMILES=False, sanitize; reject empty, internal whitespace and dummy atoms.',
           reward='canonical: +1 first valid canonical molecule in episode. qualifying: +1 first canonical molecule meeting all constraints. task_only control: +1 every qualifying output, including repeats. Others0. No separate novelty coefficient, entropy bonus or reference KL.',
           history='All ordered raw prior outputs, with RDKit validity, canonical identity, constraint status and descriptors; no truncation or hidden novelty archive. Eval prefills4 valid SMILES for unconstrained canonical only, excluded from new coverage.',
           evaluation='Exactly20 attempts per episode at every checkpoint. Four fresh fixed-seed episodes per condition and task, two downstream training seeds. Canonical empty/prefilled reported separately; property tasks start empty. Heldout files never used in training or checkpoint selection.',
           comparisons=['Canonical warm8 versus direct8 matches downstream attempts; warm8 versus direct16 matches 8 upstream+8 canonical updates.',
                        'Qualified warm6 versus direct6 matches downstream qualification attempts; warm6 versus direct22 matches 8 SMILES+8 canonical+6 qualification updates.',
                        'Qualified warm6 versus task-only warm6 shares exact initialization, prompts, schedule and budget; changes only training reward.',
                        'Attempt budgets are matched; generated token counts, optimizer steps, GPU time and number of property-training attempts differ and are logged.'],
           compute=dict(max_a10_workers=2,hard_timeout_seconds_per_worker=10800),
           limitations=['Two independent downstream seeds share one previously selected upstream SMILES adapter; not two independent full pipelines.',
                        'V1 was stopped after baseline audit found51/80 source-adapter outputs truncated at32 tokens. V2 uses compact-molecule guidance and64tokens; all primary arms rerun with fresh frozen sources. The original overall deadline is retained.',
                        'Original heldout pilot tasks are held out from this training, but have appeared in past studies; not a pristine external benchmark.',
                        'Fixed endpoints are reported; no heldout checkpoint selection. Few repetitions do not establish significance.',
                        'Molecular identity coverage is not scaffold VTC; no ring filter or therapeutic utility claim.',
                        'Old stored protocols/sources and adapters remain unchanged; this run uses the shared engine extension.'],
           source_sha256={name:sha256((root/name).read_bytes()).hexdigest() for name in source},
           task_files_sha256={name:sha256((root/name).read_bytes()).hexdigest() for name in ['configs/tasks_train.yaml','configs/tasks_eval.yaml']})
    api=CanonicalTaskAPI(p)
    for phase in phases:
        for stage in phase.get('training_stages',[phase['stage']]):api.validate_training_stage(stage)
    path.write_text(json.dumps(p,indent=2)+'\n')
    for name in source+list(p['task_files_sha256']):
        dest=output/'frozen_source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((root/name).read_bytes())
    return p
