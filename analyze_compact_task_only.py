"""Audit task-only control and pair it with the frozen direct-novelty arm."""
from pathlib import Path
from hashlib import sha256
from statistics import mean
import json
from molrl.task_aware_analysis import summarize
from report_canonical_curriculum import paired_comparison,secondary_scaffold_counts

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/compact_task_only_20261118_v1'
REFERENCE=ROOT/'results/task_aware_curriculum_20261118_v1'


def main():
    d=summarize(OUT);p=d['protocol'];reference=json.loads((REFERENCE/'comparison.json').read_text())
    expected=p['matched_reference']['protocol_sha256']
    assert sha256((REFERENCE/'protocol.json').read_bytes()).hexdigest()==expected
    for key in ['settings','model','revision','initialization_seed','expected_initial_hash','training_seeds','evaluation_seed','tasks','prompt_variant','source_smiles']:
        assert p[key]==reference['protocol'][key],key
    tasks={t['id']:t for t in p['tasks']};macro=[]
    def collect(data,origin):
        for r in data['property_macro']:
            if origin=='reference' and not r['policy'].startswith('direct'):continue
            eps=[e for e in data['evaluation_episodes'] if e['condition'].split('__')[0]==r['policy'] and tasks[e['stage'][5:]]['split']==r['split']]
            scored=[x for e in eps for x in e['rows']];valid=sum(x['valid'] for x in scored)
            macro.append(dict(r,origin=origin,attempts=len(scored),
                              satisfaction_given_valid=sum(x['constraints_satisfied'] for x in scored)/valid if valid else None,
                              mean_unique_valid_molecules=mean(e['unique_valid_molecules'] for e in eps),
                              global_unique_qualifying_molecules=len({x['canonical_smiles'] for x in scored if x['constraints_satisfied']}),
                              secondary_scaffold=secondary_scaffold_counts(eps)))
    collect(d,'task-only');collect(reference,'reference')
    episodes=d['evaluation_episodes']+[e for e in reference['evaluation_episodes'] if e['condition'].split('__')[0].startswith('direct')]
    comparisons=[]
    for update in [3,6,12,18]:
        for split in ['development','held_out_evaluation']:
            pair=paired_comparison(episodes,'task_only'+str(update),'direct'+str(update),split,tasks)
            if pair:comparisons.append(pair)
    progress={seed:max((x['update'] for x in d['training_diagnostics'] if x['seed_label']==seed),default=0) for seed in p['training_seeds']}
    result=dict(status={k:v['status'] for k,v in d['seed_status'].items()},progress=progress,
                training_attempts_audited=d['training_attempts_audited'],evaluation_attempts_audited=d['evaluation_attempts_audited'],
                balanced_macro=macro,paired_comparisons=comparisons)
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Matched compact-prompt task reward versus qualifying novelty','',
           'Task-only gives+1 for EVERY qualifying output, including repeats. Reference direct novelty gives+1 only for a first-seen qualifying molecule. '
           'The two reward variants share sourceSMILES8,18updates,8episodes/update,decoding,training/evaluation seeds,compact prompts,original constraints and optimizer. '
           'Both have2880 new training attempts per seed. Tokens/time/hardware outcomes can differ; providerA10/A10G allocation is logged.',
           '', 'Only balanced24-episode groups appear below. Qualification and binary task reward always use original hard bounds; acyclic molecules are eligible. '
           'Historical heldout is excluded from training and checkpoint selection; two downstream seeds share one upstream adapter.',
           '', '| Policy | Split | Unique qualifying molecules /20 | Validity | Qualifying /all | Qualifying /valid | Secondary scaffold VTC@20 | Pool unique qualifying /attempts |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in macro:
        conditional='n/a' if r['satisfaction_given_valid'] is None else f"{r['satisfaction_given_valid']:.1%}"
        lines.append(f"| {r['policy']} | {r['split']} | {r['mean_new_qualifying_molecules']:.2f} | {r['mean_validity']:.1%} | {r['satisfaction_all_attempts']:.1%} | {conditional} | {r['secondary_scaffold']['mean_nonempty_qualifying_scaffolds_per20']:.2f} | {r['global_unique_qualifying_molecules']} / {r['attempts']} |")
    lines+=['', '| Task-only minus novelty | Split | Mean molecule difference | Seed A | Seed B | Wins /ties /losses |',
            '| --- | --- | ---: | ---: | ---: | ---: |']
    for pair in comparisons:
        x=pair['metrics']['new_qualifying_molecules'];seeds=x['per_seed_delta']
        lines.append(f"| {pair['left']} − {pair['right']} | {pair['split']} | {x['mean_paired_delta']:+.2f} | {seeds['A']:+.2f} | {seeds['B']:+.2f} | {x['wins']} / {x['ties']} / {x['losses']} |")
    lines+=['', 'Paired differences are descriptive, not significance tests. Matching configured seeds does not guarantee identical samples across hardware. '
            'Every evaluation episode has exactly20 attempts, including failures and repeats. No therapeutic-utility claim.',
            '',f"Audited NEW task-only attempts: {d['training_attempts_audited']} training; {d['evaluation_attempts_audited']} evaluation. Status: {result['status']}."]
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['balanced_macro','paired_comparisons']},indent=2))


if __name__=='__main__':main()
