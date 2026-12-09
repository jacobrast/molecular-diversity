"""Independent audit of canonical identity, task constraints, rewards and full histories."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import math
from molrl.canonical_curriculum import CanonicalTaskAPI
from molrl.string_curriculum import advantages


def audit_episode(ep,api,evaluation):
    history=list(ep['initial_history']);stage=ep['stage']
    assert len(ep['rows'])==20
    for i,r in enumerate(ep['rows']):
        assert r['attempt']==i+1 and r['history_before']==history
        assert r['prompt']==api.prompt(stage,history,evaluation)
        fresh=api.score(r['raw_output'],history,stage)
        assert all(r[k]==v for k,v in fresh.items())
        assert len(r['response_token_ids'])==r['response_tokens']==len(r['sampling_logprobs'])
        assert r['prompt_tokens']==len(r['prompt_token_ids'])
        assert all(math.isfinite(v) and v<=1e-5 for v in r['sampling_logprobs'])
        history.append(r['raw_output'])
    assert all(ep[k]==v for k,v in api.episode_summary(ep['rows'],ep['initial_history']).items())


def summarize(root):
    root=Path(root);p=json.loads((root/'protocol.json').read_text());api=CanonicalTaskAPI(p)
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
    lines=['# Canonical-molecule curriculum and direct controls','',
           'Primary identity: RDKit canonical isomeric SMILES after atom-map removal. All valid real-atom acyclic molecules are eligible. No scaffold filter. Distinct encodings of the same molecule earn no extra novelty reward; stereoisomers/isotopes remain distinct. Physicochemical qualification uses exact inclusive descriptor bounds.','',
           'Fixed twenty-attempt episodes, full raw and scored history. Invalid outputs, repeats and off-spec outputs consume attempts. Empty versus four-prefilled histories are separated for unconstrained canonical evaluation. Qualification tasks always start empty. Qualification is based only on the stated descriptors, not therapeutic utility.','',
           'Two downstream training seeds share one previously selected SMILES adapter; they are not independent full curricula. Pretrained/source-adapter evaluations reuse common fixed seeds and can be duplicate paired controls. Four episodes per task/condition/seed. No heldout-driven checkpoint selection.','',
           'The warm canonical arm has8 downstream updates after8 upstream SMILES updates. Direct8 matches downstream attempts; direct16 matches total attempts. Qualifying warm6 follows8 SMILES+8 canonical updates. Direct qualifying6 matches downstream attempts; direct22 matches total attempts. Task-only warm6 resets to the same canonical checkpoint and changes only reward, crediting qualifying repeats. Token counts and GPU time differ.','',
           '| Policy | Property split | Episodes | Mean new qualifying molecules /20 | Validity | Satisfaction /all attempts | Full20 |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for a in macro:lines.append(f"| {a['policy']} | {a['split']} | {a['episodes']} | {a['mean_new_qualifying_molecules']:.2f} | {a['mean_validity']:.1%} | {a['satisfaction_all_attempts']:.1%} | {a['full_twenty']}/{a['episodes']} |")
    lines += ['', 'Macro rows appear only when all three tasks have completed both seeds; partial comparisons remain in the machine-readable records.','',
              '| Canonical policy | Initial history | Episodes | Mean unique molecules /20 | Mean unique valid strings /20 | Full20 |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for a in aggregate:
        if a['split']=='unconstrained':lines.append(f"| {a['policy']} | {a['history_condition']} | {a['episodes']} | {a['mean_new_qualifying_molecules']:.2f} | {a['mean_unique_valid_strings']:.2f} | {a['full_twenty']}/{a['episodes']} |")
    lines += ['',f"Seed status: `{json.dumps({k:v.get('status') for k,v in statuses.items()})}`. Audited training attempts: {result['training_attempts_audited']}; evaluation attempts: {result['evaluation_attempts_audited']}.",'',
              'The primary fields new_qualifying_molecules and unique_qualifying_molecules differ only when prefilled history contains a subsequently generated molecule. Global counts are explicitly labelled with their generated attempt budgets. Satisfaction is reported both over all attempts and conditional on valid outputs in comparison.json; no-valid-output conditional rate is null. Task reward is logged separately from novelty reward.','',
              'All source/config hashes, raw outputs, exact prompts, model revision, seeds, per-attempt descriptors, canonical identities, rewards, return-based advantages, old/new/sampling probabilities, clipping, gradient norms, memory, timings and adapters are retained. Optimizers/scalers remain on the Modal volume. Provider-preempted uncommitted work is excluded from committed counts. Per-invocation elapsed_seconds after restart is not whole-run/billed time.','',
              'This is an independently implemented molecular-identity pilot, not the original scaffold VTC benchmark. Frozen historical evaluation tasks are held out of current training but are not a pristine external dataset. Full initial history annotation differs from older experiments; compare the fresh controls within this protocol.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return result
