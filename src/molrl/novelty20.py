"""Open-ended 20-line set generation: structural novelty versus raw-string novelty."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

from molrl.chem import evaluate_smiles
from molrl.generation import extract_smiles
from molrl.tasks import MoleculeTask

MODEL='Qwen/Qwen3-4B-Instruct-2507'
REVISION='cdbee75f17c01a7cc42f958dc650907174af0554'
RUN_NAME='unconstrained-novelty20-20261117-v2'
ARMS=('scaffold_novelty','raw_novelty')
BUDGET=20
TASK=MoleculeTask('unconstrained_cores','development','Any molecular ring-and-linker core; no property constraints.',())
TRAIN_OPENINGS=[
    'Generate a set of exactly 20 different molecular ring-and-linker cores as SMILES.',
    'Propose exactly 20 molecular cores with different Bemis-Murcko scaffolds.',
    'Produce 20 structurally different ring-containing core molecules, written as SMILES.',
    'List exactly 20 distinct ring-and-linker skeletons using SMILES.',
]
EVAL_OPENINGS=[
    'Return a collection of 20 molecular cores whose Bemis-Murcko scaffolds differ from one another.',
    'Give 20 different ring-containing molecular skeletons in SMILES notation.',
]
SUFFIX=('\nMaximize differences between ring-and-linker cores, rather than changing only side chains. '
        'Use a variety of ring sizes, heteroatoms, and fused, spiro or bridged structures. '
        'There are no molecular-weight, logP, or other physicochemical constraints. '
        'Return exactly 20 lines, one SMILES per line. No numbering, headings, or explanation.')


def prompts(evaluation=False):
    return [s+SUFFIX for s in (EVAL_OPENINGS if evaluation else TRAIN_OPENINGS)]


def parse_episode(raw):
    text=raw.strip('\r\n')
    lines=text.splitlines()
    if len(lines)>=2 and lines[0].strip().lower() in {'```','```smiles'} and lines[-1].strip()=='```':
        lines=lines[1:-1]
    rows=[]
    for slot in range(BUDGET):
        line=lines[slot] if slot<len(lines) else ''
        normalized=re.sub(r'^\s*(?:\d{1,2}[.)]\s*|[-*]\s+)','',line)
        normalized=' '.join(normalized.split())
        smiles=extract_smiles(normalized)
        scored=evaluate_smiles(smiles,TASK)
        rows.append(dict(attempt=slot+1,raw_line=line,normalized_output=normalized,
                         extracted_smiles=smiles,**scored.to_dict()))
    raw_keys={r['normalized_output'] for r in rows if r['normalized_output']}
    molecules={r['canonical_smiles'] for r in rows if r['valid']}
    scaffolds={r['scaffold_smiles'] for r in rows if r['valid'] and r['scaffold_smiles']}
    return dict(raw_output=raw,attempts=rows,raw_distinct=len(raw_keys),valid_scaffolds=len(scaffolds),
                unique_valid_molecules=len(molecules),unique_qualifying_molecules=len(molecules),
                valid_count=sum(r['valid'] for r in rows),
                acyclic_count=sum(r['valid'] and not r['scaffold_smiles'] for r in rows),
                missing_slots=max(0,BUDGET-len(lines)),extra_lines=max(0,len(lines)-BUDGET),
                all_twenty_distinct_scaffolds=len(scaffolds)==20)


def reward(parsed,arm):
    key='valid_scaffolds' if arm=='scaffold_novelty' else 'raw_distinct' if arm=='raw_novelty' else None
    if key is None:raise ValueError(arm)
    return parsed[key]/BUDGET


def prepare(root,output):
    root,output=Path(root),Path(output)
    if (output/'protocol.json').exists():return json.loads((output/'protocol.json').read_text())
    output.mkdir(parents=True,exist_ok=True)
    source=['src/molrl/novelty20.py','src/molrl/novelty20_train.py','src/molrl/policy_math.py','src/molrl/chem.py','src/molrl/generation.py','modal_novelty20.py']
    data=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),status='frozen before model calls',
              run_name=RUN_NAME,model=MODEL,revision=REVISION,arms=ARMS,training_seeds={'A':7361100,'B':7361300},
              train_prompts=prompts(),evaluation_prompts=prompts(True),
              settings=dict(updates=8,epochs=2,group_size=4,learning_rate=5e-5,lora_rank=8,lora_alpha=16,
                            clip_range=.2,grad_clip=1.,entropy_coefficient=.01,kl_coefficient=0.,max_new_tokens=512,
                            temperature=1.,top_p=1.,top_k=0,precision='BF16',projection_chunk=64),
              checkpoints=[0,4,8],evaluation_episodes_per_prompt=4,evaluation_seed=73600000,
              task=asdict(TASK),task_reward_weight=0.,
              rewards={'scaffold_novelty':'distinct parsed nonempty canonical Bemis-Murcko scaffolds / 20, regardless of physicochemical properties',
                       'raw_novelty':'distinct nonempty normalized output lines / 20, regardless of parsing; garbage may earn reward'},
              update='Group-relative normalized episode reward, clipped token-ratio surrogate with equal weight per completion; no critic. Entropy bonus .01 separately logged.',
              accounting='One autoregressive completion proposes 20 lines. First 20 lines consume slots including internal blanks/invalid lines; missing lines padded invalid; extras discarded but logged.',
              parser='Strip outer code fence and optional list numbering/bullets. Collapse whitespace for raw-string identity, then use conservative existing SMILES extraction. No favorable substring search.',
              compute={'max_a10_workers':2,'timeout_seconds_per_worker':2100,'no_model_downloads':True},
              limitations=['Not original VTC@20: a 20-line joint completion conditions later outputs on all preceding output.',
                           'No property constraints. Unique qualifying molecules therefore equals unique valid molecules.',
                           'Invalid strings never acquire an invented scaffold. Raw novelty is a separate metric and can be trivially gamed.',
                           'Both arms include entropy regularization; no entropy-free control in this bounded pilot.',
                           'Two training seeds; held-out evaluation wording only, no claim of biological or therapeutic usefulness.'],
              source_sha256={p:sha256((root/p).read_bytes()).hexdigest() for p in source})
    (output/'protocol.json').write_text(json.dumps(data,indent=2)+'\n')
    for p in source:
        dst=output/'frozen_source'/p;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((root/p).read_bytes())
    return data
