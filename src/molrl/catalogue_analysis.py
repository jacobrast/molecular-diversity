"""Independent saved-action, reward, probability and coverage audits."""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, pstdev

from molrl.catalogue import BANDIT_ARMS, CHECKPOINTS, DIVERSITY_ARMS, LETTERS, distribution_metrics, group_rewards, sample_actions


def close(a,b,tolerance=3e-5):
    assert abs(a-b)<tolerance, (a,b)


def coverage_logit_gradient(probabilities,budget=20):
    derivative=[budget*(1-p)**(budget-1) for p in probabilities]
    center=sum(p*g for p,g in zip(probabilities,derivative))
    return [p*(g-center) for p,g in zip(probabilities,derivative)]


def cosine(a,b):
    denominator=math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    return sum(x*y for x,y in zip(a,b))/denominator if denominator>1e-15 else None


def summarize(output):
    root=Path(output);protocol=json.loads((root/'protocol.json').read_text())
    assert all(sha256((root/'frozen_source'/p).read_bytes()).hexdigest()==digest for p,digest in protocol['source_sha256'].items())
    cfg=protocol['settings'];ctx={r['id']:r for key in ['train_contexts','evaluation_contexts','bandit_contexts'] for r in protocol[key]}
    checkpoints=[];updates=[];seed_checks={};initial_distributions={};training_actions=0;evaluation_actions=0
    for label in ['A','B']:
        summary=json.loads((root/f'seed-{label}/training_summary.json').read_text())
        assert summary['seed']==protocol['training_seeds'][label]
        assert summary['settings']==cfg and summary['model']==protocol['model'] and summary['revision']==protocol['revision']
        assert len(set(summary['letter_token_ids']))==8
        assert set(summary['encoded_contexts'])==set(ctx)
        for context_id,encoded in summary['encoded_contexts'].items():
            assert ctx[context_id]['prompt'] in encoded['rendered_prompt'] and encoded['token_ids']
        assert set(summary['arms'])==set(DIVERSITY_ARMS+BANDIT_ARMS)
        checks={}
        for arm,arm_summary in summary['arms'].items():
            assert arm_summary['initialization_adapter_sha256']==summary['initialization']['adapter_sha256']
            assert arm_summary['initialization_head_sha256']==summary['initialization']['head_sha256']
            rows=arm_summary['updates'];assert len(rows)==32
            estimator='gapo' if arm.startswith('gapo') else 'ppo'
            kind='bandit' if arm.endswith('bandit') else 'frequency' if arm.endswith('frequency') else 'first_seen'
            first_probs={g['context_id']:g['old_probabilities'] for g in rows[0]['groups']}
            if arm in DIVERSITY_ARMS:
                first=[(g['context_id'],g['seed'],g['actions']) for g in rows[0]['groups']]
                if label in initial_distributions:assert first==initial_distributions[label]
                initial_distributions[label]=first
            for number,row in enumerate(rows,1):
                assert row['update']==number and row['estimator']==estimator and row['reward_kind']==kind
                raw=[]
                for g in row['groups']:
                    actions=g['actions'];assert len(actions)==row['group_size']
                    assert sample_actions(g['old_probabilities'],g['seed'],len(actions))==actions
                    assert g['raw_outputs']==[LETTERS[a] for a in actions]
                    assert g['rewards']==group_rewards(actions,kind)
                    assert all(0<=a<8 for a in actions)
                    for key in ['old_probabilities','new_probabilities']:
                        close(sum(g[key]),1,2e-6)
                    for a,old,new in zip(actions,g['old_selected_logprobs'],g['new_selected_logprobs']):
                        close(old,math.log(g['old_probabilities'][a]))
                        close(new,math.log(g['new_probabilities'][a]))
                    raw.extend(r-g['old_value'] for r in g['rewards'])
                    training_actions+=len(actions)
                center=mean(raw);scale=max(pstdev(raw),1e-6)
                aligns=[];kls=[];clips=[];base_kls=[];coverage_changes=[];gradient_cosines=[]
                for g in row['groups']:
                    if estimator=='gapo':
                        m=mean(g['rewards']);s=max(pstdev(g['rewards']),1e-6)
                        expected=[(r-m)/s for r in g['rewards']]
                    else:expected=[(r-g['old_value']-center)/scale for r in g['rewards']]
                    for a,b in zip(expected,g['advantages']):close(a,b,1e-4)
                    aligns.extend(a*(n-o) for a,n,o in zip(g['advantages'],g['new_selected_logprobs'],g['old_selected_logprobs']))
                    ratios=[math.exp(n-o) for n,o in zip(g['new_selected_logprobs'],g['old_selected_logprobs'])]
                    clips.extend(float(r<.8 or r>1.2) for r in ratios)
                    p,q=g['new_probabilities'],g['old_probabilities']
                    pnorm=[x/sum(p) for x in p];qnorm=[x/sum(q) for x in q]
                    coverage_changes.append(distribution_metrics(pnorm)['expected_coverage_at_20']-distribution_metrics(qnorm)['expected_coverage_at_20'])
                    ideal=coverage_logit_gradient(qnorm)
                    sampled_gradient=[mean(a*((1 if action==j else 0)-qnorm[j]) for a,action in zip(g['advantages'],g['actions'])) for j in range(8)]
                    alignment=cosine(ideal,sampled_gradient)
                    if alignment is not None:gradient_cosines.append(alignment)
                    kls.append(sum(x*math.log(x/y) for x,y in zip(p,q) if x))
                    base_kls.append(sum(x*math.log(x/y) for x,y in zip(p,first_probs[g['context_id']]) if x))
                close(mean(aligns),row['advantage_delta_logprob_alignment'])
                close(mean(kls),row['policy_kl_to_old'])
                close(mean(base_kls),row['policy_kl_to_base'])
                close(mean(clips),row['ppo_clip_fraction'])
                epoch=row['epoch_diagnostics'][0]
                actor=epoch['actor_gradient_norm'];critic=math.hypot(epoch['critic_gradient_norm_on_adapter'],epoch['critic_gradient_norm_on_head'])
                combined=epoch['combined_gradient_norm_preclip']
                bound_error=max(0,abs(actor-critic)-combined,combined-actor-critic)/max(actor+critic,1e-12)
                # Components and combined gradients use separate BF16 backward passes.
                assert bound_error<.01, (actor,critic,combined,bound_error)
                updates.append(dict(seed_label=label,arm=arm,**{k:v for k,v in row.items() if k!='groups'},
                                    critic_to_actor_gradient_ratio=critic/max(actor,1e-12),
                                    gradient_norm_bound_relative_error=bound_error,
                                    training_expected_coverage_change=mean(coverage_changes),
                                    action_logit_gradient_cosine_to_exact_coverage=mean(gradient_cosines) if gradient_cosines else None))
            checks[arm]=dict(updates_audited=32,samples=arm_summary['samples'],
                             lora_max_abs_delta=arm_summary['lora_max_abs_delta'],
                             mean_update_seconds=mean(r['seconds'] for r in rows),
                             peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                             mean_actor_gradient_norm=mean(r['epoch_diagnostics'][0]['actor_gradient_norm'] for r in rows),
                             mean_critic_adapter_gradient_norm=mean(r['epoch_diagnostics'][0]['critic_gradient_norm_on_adapter'] for r in rows),
                             fraction_updates_negative_alignment=mean(r['advantage_delta_logprob_alignment']<0 for r in rows),
                             mean_zero_variance_group_fraction=mean(r['zero_reward_variance_groups']/len(r['groups']) for r in rows))
        seed_checks[label]=dict(arms=checks,elapsed_seconds=summary['elapsed_seconds'],gpu=summary['gpu'],
                               initialization=summary['initialization'])
        for row in summary['checkpoints']:
            assert row['update'] in CHECKPOINTS
            expected=distribution_metrics(row['probabilities'])
            for key,value in expected.items():close(value,row[key],1e-8)
            context=ctx[row['context_id']]
            assert row['by_scaffold']=={e['scaffold']:row['probabilities'][i] for i,e in enumerate(context['entries'])}
            assert len(row['episodes'])==32
            for episode in row['episodes']:
                a=episode['actions'];assert len(a)==episode['attempts']==20
                assert a==sample_actions(row['probabilities'],episode['seed'],20)
                assert episode['raw_outputs']==[LETTERS[i] for i in a]
                assert episode['scaffolds']==[context['entries'][i]['scaffold'] for i in a]
                assert episode['unique_scaffolds']==episode['unique_molecules']==len(set(a))
                evaluation_actions+=20
            close(mean(e['unique_scaffolds'] for e in row['episodes']),row['sampled_mean_coverage_at_20'])
            checkpoints.append(dict(seed_label=label,**row))
    aggregate={}
    for arm in DIVERSITY_ARMS+BANDIT_ARMS:
        aggregate[arm]={}
        for update in CHECKPOINTS:
            rows=[r for r in checkpoints if r['arm']==arm and r['update']==update]
            assert len(rows)==(2 if arm.endswith('bandit') else 16)
            fields=['expected_coverage_at_20','entropy_nats','effective_scaffolds','maximum_probability',
                    'js_to_uniform_nats','sampled_mean_coverage_at_20','target_probability','allowed_letter_probability_unmasked']
            aggregate[arm][str(update)]={k:mean(r[k] for r in rows) for k in fields}
    assert training_actions==65536
    assert evaluation_actions==166400
    result=dict(protocol=protocol,aggregate=aggregate,checkpoint_distributions=checkpoints,
                update_diagnostics=updates,training_audits=seed_checks,
                training_actions_audited=training_actions,evaluation_actions_audited=evaluation_actions,
                zero_training_reference=aggregate['ppo_frequency']['0'],
                uniform_reference=distribution_metrics([1/8]*8),
                labels={'coverage':'Catalogue coverage among 20 IID masked-ID choices; not molecular VTC.',
                        'scaffolds':'Eight distinct verified cores, one canonical representative molecule each.',
                        'rates':'Validity is forced by the action mask, not learned SMILES validity.'})
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
