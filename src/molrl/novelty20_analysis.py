"""Independent audits and summaries for unconstrained 20-line generation."""

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean,pstdev

from molrl.novelty20 import ARMS,parse_episode,reward


def audited_parse(row):
    from rdkit import Chem,rdBase
    with rdBase.BlockLogs():fresh=parse_episode(row['raw_output'])
    for key in ['raw_distinct','valid_scaffolds','unique_valid_molecules','unique_qualifying_molecules','valid_count',
                'acyclic_count','missing_slots','extra_lines','all_twenty_distinct_scaffolds','attempts']:
        assert row[key]==fresh[key],key
    assert len(fresh['attempts'])==20
    disconnected=0;no_stereo=set()
    for attempt in fresh['attempts']:
        if attempt['valid']:
            mol=Chem.MolFromSmiles(attempt['canonical_smiles'])
            disconnected+=len(Chem.GetMolFrags(mol))>1
            if attempt['scaffold_smiles']:
                no_stereo.add(Chem.MolToSmiles(Chem.MolFromSmiles(attempt['scaffold_smiles']),isomericSmiles=False))
    return dict(disconnected_valid_outputs=disconnected,stereo_insensitive_scaffolds=len(no_stereo))


def summarize(output):
    root=Path(output);protocol=json.loads((root/'protocol.json').read_text())
    assert all(sha256((root/'frozen_source'/p).read_bytes()).hexdigest()==h for p,h in protocol['source_sha256'].items())
    cfg=protocol['settings'];evaluation=[];updates=[];checks={};training_slots=0;evaluation_slots=0
    for label in ['A','B']:
        s=json.loads((root/f'seed-{label}/training_summary.json').read_text())
        assert s['settings']==cfg and s['model']==protocol['model'] and s['revision']==protocol['revision']
        assert set(s['arms'])==set(ARMS)
        first_trace=None
        for arm,a in s['arms'].items():
            assert a['initialization_sha256']==s['initialization_sha256']
            assert len(a['updates'])==cfg['updates']
            trace=sha256(json.dumps([r['raw_output'] for r in a['updates'][0]['samples']]).encode()).hexdigest()
            if first_trace is None:first_trace=trace
            else:assert trace==first_trace
            for number,row in enumerate(a['updates'],1):
                assert row['update']==number and len(row['samples'])==cfg['group_size']
                rewards=[reward(r,arm) for r in row['samples']]
                center=mean(rewards);scale=max(pstdev(rewards),1e-6)
                clip=[];kls=[];align=[]
                for i,r in enumerate(row['samples']):
                    assert r['seed']==protocol['training_seeds'][label]+number*1000+i
                    assert r['prompt']==protocol['train_prompts'][(number-1)%len(protocol['train_prompts'])]
                    audited_parse(r);training_slots+=20
                    assert abs(r['episode_reward']-rewards[i])<1e-6
                    assert abs(r['episode_advantage']-(rewards[i]-center)/scale)<1e-4
                    assert len(r['old_logprobs'])==len(r['new_logprobs'])==len(r['reference_logprobs'])==r['response_tokens']==len(r['response_token_ids'])
                    delta=[n-o for n,o in zip(r['new_logprobs'],r['old_logprobs'])]
                    ratios=[math.exp(x) for x in delta]
                    clip.append(mean(x<.8 or x>1.2 for x in ratios))
                    kls.append(mean(ratio-1-x for ratio,x in zip(ratios,delta)))
                    align.append(r['episode_advantage']*mean(delta))
                assert abs(row['clip_fraction']-mean(clip))<1e-5
                assert abs(row['approx_kl_to_old']-mean(kls))<1e-4
                assert abs(row['advantage_logprob_delta']-mean(align))<1e-5
                updates.append(dict(seed_label=label,**{k:v for k,v in row.items() if k!='samples'},
                                    train_mean_valid_scaffolds=mean(r['valid_scaffolds'] for r in row['samples']),
                                    train_mean_raw_distinct=mean(r['raw_distinct'] for r in row['samples'])))
        checks[label]=dict(initialization_sha256=s['initialization_sha256'],first_rollout_trace_sha256=first_trace,
                           initial_rollouts_match=True,gpu=s['gpu'],elapsed_seconds=s['elapsed_seconds'],
                           max_reserved_gib=max(r['peak_reserved_gib'] for a in s['arms'].values() for r in a['updates']))
        keys=set()
        for r in s['evaluations']:
            key=(r['arm'],r['update'],r['prompt_index'],r['episode'])
            assert key not in keys;keys.add(key)
            assert r['prompt']==protocol['evaluation_prompts'][r['prompt_index']]
            assert r['seed']==protocol['evaluation_seed']+r['prompt_index']*10000+r['episode']
            extra=audited_parse(r);evaluation_slots+=20
            evaluation.append(dict(seed_label=label,**r,**extra))
    expected_training=2*len(ARMS)*cfg['updates']*cfg['group_size']*20
    expected_evaluation=2*len(protocol['evaluation_prompts'])*protocol['evaluation_episodes_per_prompt']*(1+len(ARMS)*(len(protocol['checkpoints'])-1))*20
    assert training_slots==expected_training and evaluation_slots==expected_evaluation
    aggregate={}
    conditions=[('pretrained',0)]+[(arm,u) for arm in ARMS for u in protocol['checkpoints'] if u]
    for arm,update in conditions:
        rows=[r for r in evaluation if r['arm']==arm and r['update']==update]
        assert len(rows)==16
        unions={key:set() for key in ['valid_molecules','valid_scaffolds','raw_strings']}
        for row in rows:
            for attempt in row['attempts']:
                if attempt['valid']:unions['valid_molecules'].add(attempt['canonical_smiles'])
                if attempt['valid'] and attempt['scaffold_smiles']:unions['valid_scaffolds'].add(attempt['scaffold_smiles'])
                if attempt['normalized_output']:unions['raw_strings'].add(attempt['normalized_output'])
        aggregate[f'{arm}:{update}']=dict(arm=arm,update=update,episodes=len(rows),attempt_slots=320,
            **{f'mean_{k}':mean(r[k] for r in rows) for k in ['valid_scaffolds','raw_distinct','unique_valid_molecules','unique_qualifying_molecules','stereo_insensitive_scaffolds']},
            validity=sum(r['valid_count'] for r in rows)/320,
            full_twenty_scaffold_episodes=sum(r['all_twenty_distinct_scaffolds'] for r in rows),
            full_twenty_scaffold_fraction=mean(r['all_twenty_distinct_scaffolds'] for r in rows),
            full_twenty_raw_fraction=mean(r['raw_distinct']==20 for r in rows),
            best_episode_scaffolds=max(r['valid_scaffolds'] for r in rows),
            missing_slots=sum(r['missing_slots'] for r in rows),extra_lines=sum(r['extra_lines'] for r in rows),
            truncation_fraction=mean(r['truncated'] for r in rows),
            disconnected_valid_outputs=sum(r['disconnected_valid_outputs'] for r in rows),
            mean_response_tokens=mean(r['response_tokens'] for r in rows),
            **{f'global_unique_{k}_at_320_slots':len(v) for k,v in unions.items()})
    best=max(evaluation,key=lambda r:r['valid_scaffolds'])
    result=dict(protocol=protocol,aggregate=aggregate,evaluation_episodes=evaluation,
                update_diagnostics=updates,training_audits=checks,training_slots_audited=training_slots,
                evaluation_slots_audited=evaluation_slots,best_observed_episode={k:best[k] for k in ['seed_label','arm','update','prompt_index','episode','valid_scaffolds','raw_distinct','attempts']})
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
