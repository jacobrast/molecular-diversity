"""Independent audit of the optional fixed-endpoint assessment; never train."""
from pathlib import Path
from statistics import mean
import json
from molrl.task_aware_analysis import summarize
from report_canonical_curriculum import secondary_scaffold_counts,paired_comparison

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/compact_transfer_20261118_v1'


def main():
    d=summarize(OUT);p=d['protocol'];tasks={t['id']:t for t in p['tasks']}
    assert d['training_attempts_audited']==0 and not d['training_diagnostics']
    assert d['evaluation_attempts_audited']<=p['attempt_budget']['evaluation_both_seeds']
    for label,status in d['seed_status'].items():
        events=OUT/f'seed-{label}'/'events.jsonl'
        if events.exists():assert all(json.loads(line)['kind']!='update' for line in events.read_text().splitlines())
        for name,phase in status.get('phases',{}).items():
            assert phase['updates']==0
            assert phase['phase_initial_hash']==phase['final_hash']==p['source_adapters'][label][name]['fingerprint']
    macro=[]
    for r in d['property_macro']:
        eps=[e for e in d['evaluation_episodes'] if e['condition'].split('__')[0]==r['policy'] and tasks[e['stage'][5:]]['split']==r['split']]
        scored=[x for e in eps for x in e['rows']];valid=sum(x['valid'] for x in scored)
        macro.append(dict(r,attempts=len(scored),training_attempts_per_policy=p['training_budget_per_policy'][r['policy']],
                          satisfaction_given_valid=sum(x['constraints_satisfied'] for x in scored)/valid if valid else None,
                          mean_unique_valid_molecules=mean(e['unique_valid_molecules'] for e in eps),
                          global_unique_qualifying_molecules=len({x['canonical_smiles'] for x in scored if x['constraints_satisfied']}),
                          secondary_scaffold=secondary_scaffold_counts(eps)))
    paired=[]
    for left,right in [('new_staged18','new_direct18'),('task_only18','new_direct18'),('old_direct22','new_direct18')]:
        for split in ['development','held_out_evaluation']:
            x=paired_comparison(d['evaluation_episodes'],left,right,split,tasks)
            if x:paired.append(x)
    complete=all(x['status']=='complete' for x in d['seed_status'].values())
    if complete:assert d['evaluation_attempts_audited']==p['attempt_budget']['evaluation_both_seeds']
    result=dict(status='complete' if complete else 'running or incomplete',training_attempts_audited=0,
                evaluation_attempts_audited=d['evaluation_attempts_audited'],balanced_macro=macro,paired_comparisons=paired)
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Fixed-endpoint compact-prompt assessment','',p['comparison'],'',p['selection'],'',
           'All endpoints are fixed final checkpoints; none is selected using held-out results. '
           'No gradient update is permitted, and loaded/final adapter fingerprints must match. '
           'Audited counts refer to retained attempts; all20 attempts, including failures, consume each episode budget.',
           '', '| Model policy | Split | Project RL attempts | Qualifying molecules /20 | Validity | Qualifying /all | Unique valid molecules /20 | Secondary scaffold VTC@20 | Pool qualifying molecules /attempts |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in macro:
        lines.append(f"| {r['policy']} | {r['split']} | {r['training_attempts_per_policy']} | {r['mean_new_qualifying_molecules']:.2f} | {r['mean_validity']:.1%} | {r['satisfaction_all_attempts']:.1%} | {r['mean_unique_valid_molecules']:.2f} | {r['secondary_scaffold']['mean_nonempty_qualifying_scaffolds_per20']:.2f} | {r['global_unique_qualifying_molecules']} / {r['attempts']} |")
    lines+=['',f"Status: {result['status']}; committed assessment attempts: {result['evaluation_attempts_audited']}; training updates:0.",'',
            'Balanced rows require both seeds and all three tasks in the split. Two downstream seeds share one upstream adapter; '
            'baseline/source reuse configured sampler seeds across hardware, not independent initializations. '
            'Molecular identity includes acyclic, stereo, isotope and charge distinctions; no salt/tautomer normalization or therapeutic claim. '
            'Historical held-out tasks have been evaluated previously. Fresh assessment seeds do not create a pristine new task split.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['balanced_macro','paired_comparisons']},indent=2))


if __name__=='__main__':main()
