"""Task-aware run audit, with strict original constraints at every reward stage.

Uses the established episode audit; the run-level audit is preserved separately
so active canonical-v2 sources and their resume hashes remain unchanged.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import math
from molrl.task_aware_curriculum import TaskAwareAPI
from molrl.canonical_curriculum_analysis import audit_episode
from molrl.string_curriculum import advantages


def summarize(root):
    root=Path(root);p=json.loads((root/'protocol.json').read_text());api=TaskAwareAPI(p)
    for path,digest in {**p['source_sha256'],**p['task_files_sha256']}.items():
        assert sha256((root/'frozen_source'/path).read_bytes()).hexdigest()==digest
    episodes=[];updates=[];statuses={};initializations=[]
    for label in p['training_seeds']:
        folder=root/f'seed-{label}'
        status=folder/'training_summary.json'
        statuses[label]=json.loads(status.read_text()) if status.exists() else {'status':'running or incomplete'}
        file=folder/'events.jsonl'
        seen=set()
        if file.exists():
            for line in file.read_text().splitlines():
                event=json.loads(line)
                if event['kind']=='initialization':
                    assert event['initial_hash']==p['expected_initial_hash']
                    initializations.append(dict(seed_label=label,**event))
                if event['kind']!='update':continue
                r=event['row'];key=(r['phase'],r['update']);assert key not in seen;seen.add(key)
                phase=next(ph for ph in p['phases'] if ph['name']==r['phase'])
                stages=phase.get('training_stages',[phase['stage']])
                assert r['stage']==stages[(r['update']-1)%len(stages)]
                api.validate_training_stage(r['stage'])
                for ep in r['episodes']:audit_episode(ep,api,False)
                a=advantages([[s['reward'] for s in ep['rows']] for ep in r['episodes']])
                align=[];kl=[];clip=[];sampling_error=[]
                for i,ep in enumerate(r['episodes']):
                    for j,s in enumerate(ep['rows']):
                        assert abs(s['advantage']-a[i][j])<1e-8
                        assert s['batch_rng_seed']==p['training_seeds'][label]+100000+r['update']*1000+j
                        assert s['batch_index']==i
                        assert len(s['old_logprobs'])==len(s['new_logprobs'])==s['response_tokens']
                        delta=[new-old for new,old in zip(s['new_logprobs'],s['old_logprobs'])]
                        assert all(math.isfinite(v) for v in delta)
                        ratio=[math.exp(v) for v in delta]
                        align.append(s['advantage']*sum(delta))
                        kl.append(mean(q-1-d for q,d in zip(ratio,delta)))
                        clip.append(mean(q<.8 or q>1.2 for q in ratio))
                        sampling_error += [abs(x-y) for x,y in zip(s['sampling_logprobs'],s['old_logprobs'])]
                assert abs(mean(align)-r['advantage_logprob_alignment'])<1e-5
                assert abs(mean(kl)-r['approximate_kl'])<1e-5
                assert abs(mean(clip)-r['clip_fraction'])<1e-6
                assert abs(max(sampling_error)-r['max_sampling_teacher_abs_delta'])<1e-6
                assert r['zero_advantage']==all(v==0 for row in a for v in row)
                assert r['optimizer_steps']==(0 if r['zero_advantage'] else p['settings']['epochs'])
                updates.append(dict(seed_label=label,**{k:v for k,v in r.items() if k!='episodes'}))
        for file in sorted((folder/'evaluation').glob('*/*.json')):
            for ep in json.loads(file.read_text()):
                audit_episode(ep,api,True)
                spec=api.evaluation_spec(ep['stage']);ci=spec['history_conditions'].index(ep['history_condition'])
                seed=p['evaluation_seed']+spec['seed_offset']+ci*1000
                expected=[] if ep['history_condition']=='empty' else api.initial_history(ep['stage'],seed+ep['episode'],4)
                assert ep['initial_history']==expected
                for t,r in enumerate(ep['rows']):assert r['batch_rng_seed']==seed+t and r['batch_index']==ep['episode']
                episodes.append(dict(seed_label=label,**ep))
    groups=defaultdict(list)
    for ep in episodes:groups[(ep['condition'],ep['history_condition'])].append(ep)
    aggregate=[]
    for (condition,history),rows in sorted(groups.items()):
        task=api.task(rows[0]['stage'])
        fields=['new_qualifying_molecules','unique_qualifying_molecules','unique_valid_molecules','unique_valid_strings','unique_nonempty_strings',
                'validity_rate','satisfaction_all_attempts','mean_task_reward']
        scored=[r for ep in rows for r in ep['rows']]
        aggregate.append(dict(condition=condition,policy=condition.split('__')[0],task_id=task.id if task else 'canonical',
                              split=task.split if task else 'unconstrained',history_condition=history,
                              episodes=len(rows),attempts=len(rows)*20,seeds=sorted({r['seed_label'] for r in rows}),
                              **{'mean_'+field:mean(ep[field] for ep in rows) for field in fields},
                              satisfaction_given_valid=sum(r['constraints_satisfied'] for r in scored)/sum(r['valid'] for r in scored) if any(r['valid'] for r in scored) else None,
                              full_twenty=sum(ep['full_twenty'] for ep in rows),best=max(ep['new_qualifying_molecules'] for ep in rows),
                              global_unique_qualifying_molecules=len({r['canonical_smiles'] for r in scored if r['constraints_satisfied']}),
                              qualifying_acyclic_attempts=sum(r['constraints_satisfied'] and r['ring_count']==0 for r in scored),
                              invalid=sum(not r['valid'] for r in scored),valid_repeats=sum(r['valid'] and not r['is_new_molecule'] for r in scored),
                              truncated=sum(r['truncated'] for r in scored)))
    macro=[]
    for policy in sorted({a['policy'] for a in aggregate}):
        for split in ['development','held_out_evaluation']:
            rows=[a for a in aggregate if a['policy']==policy and a['split']==split and a['history_condition']=='empty']
            expected={t.id for t in api.tasks.values() if t.split==split}
            complete=len(rows)==len(expected) and {r['task_id'] for r in rows}==expected and all(r['episodes']==8 for r in rows)
            if not complete:continue
            macro.append(dict(policy=policy,split=split,tasks=len(rows),episodes=sum(r['episodes'] for r in rows),
                              mean_new_qualifying_molecules=mean(r['mean_new_qualifying_molecules'] for r in rows),
                              mean_validity=mean(r['mean_validity_rate'] for r in rows),
                              satisfaction_all_attempts=mean(r['mean_satisfaction_all_attempts'] for r in rows),
                              full_twenty=sum(r['full_twenty'] for r in rows)))
    result=dict(protocol=p,seed_status=statuses,aggregate=aggregate,property_macro=macro,training_diagnostics=updates,
                evaluation_episodes=episodes,initializations=initializations,
                training_attempts_audited=len(updates)*p['settings']['episodes_per_update']*20,
                evaluation_attempts_audited=len(episodes)*20)
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
