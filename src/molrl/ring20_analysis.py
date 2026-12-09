"""Audit grammar state, molecular identity, exploration support and RL credit."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean,pstdev
from molrl.ring_grammar import RingGrammar
from molrl.novelty20 import parse_episode


def audit_episode(row):
    from rdkit import rdBase
    g=RingGrammar();text='';choices=[]
    assert len(row['character_actions'])==len(row['allowed_indices'])==len(row['sampling_logprobs'])==row['response_tokens']
    for action,allowed,lp in zip(row['character_actions'],row['allowed_indices'],row['sampling_logprobs']):
        assert allowed==g.allowed() and action in allowed
        text+=g.step(action);choices.append(len(allowed)>1)
        assert lp<=1e-6 and math.isfinite(lp)
        if len(allowed)==1:assert abs(lp)<1e-6
        elif row['epsilon']>0:assert lp>=math.log(row['epsilon']/len(allowed))-1e-5
    assert g.done and text==row['raw_output']
    with rdBase.BlockLogs():fresh=parse_episode(text)
    for key in ['attempts','valid_scaffolds','raw_distinct','unique_valid_molecules','unique_qualifying_molecules','valid_count']:
        assert fresh[key]==row[key]
    assert row['valid_count']==20 and row['missing_slots']==0
    return choices


def summarize(output):
    root=Path(output);protocol=json.loads((root/'protocol.json').read_text())
    assert all(sha256((root/'frozen_source'/p).read_bytes()).hexdigest()==h for p,h in protocol['source_sha256'].items())
    episodes=[];updates=[];seed_status={};training_slots=0
    for label in ['A','B']:
        path=root/f'seed-{label}/training_summary.json'
        if path.exists():
            s=json.loads(path.read_text())
        else:
            seed_root=path.parent
            if not (seed_root/'events.jsonl').exists():continue
            s=dict(settings=protocol['settings'],status='partial: no final training summary',
                   elapsed_seconds=None,gpu='not recorded in final summary',initial_hash=None,
                   evaluations=[json.loads(p.read_text()) for p in sorted((seed_root/'evaluation_cache').rglob('*.json'))])
        assert s['settings']==protocol['settings']
        seed_status[label]={'status':s['status'],'elapsed_seconds':s['elapsed_seconds'],'gpu':s['gpu'],'initial_hash':s['initial_hash']}
        events=root/f'seed-{label}/events.jsonl'
        seen=set()
        for line in events.read_text().splitlines():
            e=json.loads(line)
            if e['kind']!='update':continue
            arm=e['arm'];row=e['row'];key=(arm,row['update'])
            assert key not in seen;seen.add(key)
            rewards=[r['valid_scaffolds']/20 if arm=='scaffold_reward' else 0. for r in row['samples']]
            center=mean(rewards);scale=max(pstdev(rewards),1e-6)
            alignment=[];clip=[];kl=[]
            for i,r in enumerate(row['samples']):
                choices=audit_episode(r);training_slots+=20
                assert abs(r['reward']-rewards[i])<1e-6
                assert abs(r['advantage']-(rewards[i]-center)/scale)<1e-4
                assert len(r['new_logprobs'])==len(choices)
                ds=[n-o for n,o,c in zip(r['new_logprobs'],r['sampling_logprobs'],choices) if c]
                ratios=[math.exp(x) for x in ds]
                alignment.append(r['advantage']*mean(ds));clip.append(mean(x<.8 or x>1.2 for x in ratios))
                kl.append(mean(p-1-d for p,d in zip(ratios,ds)))
                assert abs(alignment[-1]-r['advantage_delta_logprob'])<1e-5
                assert 0<=r['choice_entropy']<=math.log(5)+1e-5
            updates.append(dict(seed_label=label,**{k:v for k,v in row.items() if k!='samples'},
                                clip_fraction=mean(clip),approx_kl_to_old=mean(kl),advantage_delta_logprob=mean(alignment)))
        for r in s['evaluations']:
            audit_episode(r)
            sizes=[sum(char in {'C','N','O','S'} for char in a['raw_line']) for a in r['attempts']]
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold
            generic={Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(Chem.MolFromSmiles(a['scaffold_smiles'])),isomericSmiles=False) for a in r['attempts']}
            episodes.append(dict(seed_label=label,**r,mean_ring_atoms=mean(sizes),generic_carbon_scaffolds=len(generic)))
    aggregate={}
    for arm in ['pretrained']+protocol['arms']:
        for update in protocol['checkpoints']:
            for epsilon in protocol['evaluation']['modes']:
                rows=[r for r in episodes if r['arm']==arm and r['update']==update and r['epsilon']==epsilon]
                if not rows:continue
                aggregate[f'{arm}:{update}:{epsilon}']=dict(arm=arm,update=update,epsilon=epsilon,episodes=len(rows),attempt_slots=20*len(rows),
                    mean_scaffolds=mean(r['valid_scaffolds'] for r in rows),mean_raw=mean(r['raw_distinct'] for r in rows),
                    mean_unique_qualifying_molecules=mean(r['unique_qualifying_molecules'] for r in rows),
                    full_twenty=sum(r['valid_scaffolds']==20 for r in rows),full_twenty_fraction=mean(r['valid_scaffolds']==20 for r in rows),
                    mean_ring_atoms=mean(r['mean_ring_atoms'] for r in rows),
                    mean_generic_carbon_scaffolds=mean(r['generic_carbon_scaffolds'] for r in rows),
                    validity=1.,best_scaffolds=max(r['valid_scaffolds'] for r in rows),
                    global_scaffolds=len({a['scaffold_smiles'] for r in rows for a in r['attempts']}))
    result=dict(protocol=protocol,aggregate=aggregate,evaluation_episodes=episodes,update_diagnostics=updates,
                seed_status=seed_status,training_slots_audited=training_slots,evaluation_slots_audited=20*len(episodes),
                best_observed_episode=max(episodes,key=lambda r:r['valid_scaffolds']) if episodes else None)
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
