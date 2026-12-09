"""Audit task-aware training; report original hard task metrics at every stage."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv
import json
from molrl.task_aware_analysis import summarize
from report_canonical_curriculum import paired_comparison,secondary_scaffold_counts

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/task_aware_curriculum_20261118_v1'


def main():
    d=summarize(OUT);tasks={t['id']:t for t in d['protocol']['tasks']}
    eps=d['evaluation_episodes'];macro=[]
    for a in d['property_macro']:
        rows=[e for e in eps if e['condition'].split('__')[0]==a['policy'] and tasks[e['stage'][5:]]['split']==a['split']]
        scored=[r for e in rows for r in e['rows']];valid=sum(r['valid'] for r in scored)
        macro.append(dict(a,attempts=len(scored),satisfaction_given_valid=sum(r['constraints_satisfied'] for r in scored)/valid if valid else None,
                          mean_unique_valid_molecules=mean(e['unique_valid_molecules'] for e in rows),
                          global_unique_qualifying_molecules=len({r['canonical_smiles'] for r in scored if r['constraints_satisfied']}),
                          truncated=sum(r['truncated'] for r in scored),secondary_scaffold=secondary_scaffold_counts(rows)))
    comparisons=[]
    for k in [3,6,12,18]:
        for split in ['development','held_out_evaluation']:
            paired=paired_comparison(eps,'staged'+str(k),'direct'+str(k),split,tasks)
            if paired:comparisons.append(paired)
    progress={seed:{} for seed in d['protocol']['training_seeds']}
    for seed in progress:
        for phase in d['protocol']['phases']:
            rows=[r for r in d['training_diagnostics'] if r['seed_label']==seed and r['phase']==phase['name']]
            assert all(r['max_sampling_teacher_abs_delta']<1 for r in rows)
            progress[seed][phase['name']]=dict(updates=len(rows),planned_updates=phase['updates'],
                                             actual_optimizer_steps=sum(r['optimizer_steps'] for r in rows),
                                             peak_reserved_gib=max((r['peak_reserved_gib'] for r in rows),default=None),
                                             rollout_seconds=sum(r['rollout_seconds'] for r in rows),
                                             update_seconds=sum(r['seconds'] for r in rows),
                                             response_tokens=sum(r['response_tokens'] for r in rows))
    result=dict(status={k:v['status'] for k,v in d['seed_status'].items()},progress=progress,
                balanced_macro=macro,paired_comparisons=comparisons,
                training_attempts_audited=d['training_attempts_audited'],evaluation_attempts_audited=d['evaluation_attempts_audited'])
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fields=['seed_label','condition','episode','stage','new_qualifying_molecules','unique_valid_molecules',
            'unique_valid_strings','validity_rate','satisfaction_all_attempts','satisfaction_given_valid','mean_task_reward','full_twenty']
    with (OUT/'episode_scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for e in eps:writer.writerow({k:e[k] for k in fields})
    lines=['# Task-aware novelty curriculum versus direct strict novelty','',
           'Status: '+json.dumps(result['status'])+'. Prompt: '+d['protocol']['prompt_variant']+'.',
           '', 'Both arms start from the same saved SMILES8 adapter and receive18 new updates with8 twenty-attempt episodes/update. '
           'Staged training uses3 valid-novelty,3 soft-constraint-novelty and12 strict qualifying-novelty updates; direct uses18 strict updates. '
           'Original task prompts are identical in training/evaluation and across reward stages. Tokens, GPU time and strict-target exposure are not matched.',
           '', 'Every reported molecule score uses ORIGINAL hard physicochemical bounds, including during soft-reward training. '
           'Acyclic molecules qualify normally. Canonical isomeric identity removes alternative encodings, preserves stereo/isotopes/charges and does not standardize salts/tautomers. '
           'Secondary historical nonempty-scaffold VTC@20 is separately labelled. No therapeutic utility is claimed.',
           '', 'Prompt selection used only the separate frozen development diagnostic. Fixed endpoints are evaluated; held-out tasks are not used for checkpoint selection. '
           'Two downstream seeds share one upstream adapter. Baseline/source common-seed sampler repetitions across hardware are not eight independently seeded draws.',
           '', '| Policy | Split | Episodes | Unique qualifying molecules /20 | Validity | Qualifying /all | Qualifying /valid | Secondary scaffold VTC@20 | Global unique qualifying /attempts |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for a in macro:
        conditional='n/a' if a['satisfaction_given_valid'] is None else f"{a['satisfaction_given_valid']:.1%}"
        lines.append(f"| {a['policy']} | {a['split']} | {a['episodes']} | {a['mean_new_qualifying_molecules']:.2f} | {a['mean_validity']:.1%} | {a['satisfaction_all_attempts']:.1%} | {conditional} | {a['secondary_scaffold']['mean_nonempty_qualifying_scaffolds_per20']:.2f} | {a['global_unique_qualifying_molecules']} / {a['attempts']} |")
    lines+=['', 'Rows appear only after all three tasks complete both downstream seeds; partial data remain machine-readable.',
            '', '| Staged minus direct | Split | Mean qualifying-molecule difference | Seed A | Seed B | Wins /ties /losses |',
            '| --- | --- | ---: | ---: | ---: | ---: |']
    for a in comparisons:
        m=a['metrics']['new_qualifying_molecules'];seeds=m['per_seed_delta']
        lines.append(f"| {a['left']} − {a['right']} | {a['split']} | {m['mean_paired_delta']:+.2f} | {seeds['A']:+.2f} | {seeds['B']:+.2f} | {m['wins']} / {m['ties']} / {m['losses']} |")
    lines+=['',f"Audited training attempts: {d['training_attempts_audited']}; evaluation attempts: {d['evaluation_attempts_audited']}.",
            '', 'Saved raw attempts retain all failures and capped outputs. Each evaluation episode has exactly20 attempts. '
            'Per-attempt original task reward, actual training reward, soft proximity, novelty, descriptors and full histories are distinct logged fields. '
            'Probability safety diagnostics, gradients, timings and peak memory are retained. Restarted elapsed_seconds is invocation time, not billed whole-run time.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['balanced_macro','paired_comparisons']},indent=2))


if __name__=='__main__':main()
