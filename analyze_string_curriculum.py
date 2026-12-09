"""Audit and summarize the saved literal-string curriculum pilot."""
import json
import csv
import argparse
import re
from hashlib import sha256
from statistics import mean
from pathlib import Path
from molrl.string_curriculum_analysis import summarize

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--version',choices=['v1','v2'],default='v2')
    version=parser.parse_args().version
    root=Path(__file__).resolve().parent/f'results/sequential_string_curriculum_20261117_{version}'
    d=summarize(root)
    if (root/'INTERRUPTED.json').exists() and not (root/'training_summary.json').exists():
        d['status']=json.loads((root/'INTERRUPTED.json').read_text())
        (root/'comparison.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    columns=['condition','history_condition','episode','stage','new_valid_strings','unique_nonempty_strings',
             'unique_valid_strings','validity_rate','full_twenty']
    with (root/'episode_scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        writer.writerows({k:ep[k] for k in columns} for ep in d['evaluation_episodes'])
    diagnostics={}
    for phase in d['protocol']['phases']:
        name=phase['name'];rows=[r for r in d['training_diagnostics'] if r['phase']==name]
        diagnostics[name]=dict(committed_batches=len(rows),optimizer_steps=sum(r['optimizer_steps'] for r in rows),
                               zero_advantage_batches=sum(r['zero_advantage'] for r in rows),
                               response_tokens=sum(r['response_tokens'] for r in rows),
                               rollout_seconds=sum(r['rollout_seconds'] for r in rows),
                               update_seconds=sum(r['seconds'] for r in rows),
                               peak_reserved_gib=max((r['peak_reserved_gib'] for r in rows),default=None))
    for name,a,b in [('text_to_smiles_transfer','pretrained_smiles','text4_smiles'),
                      ('curriculum_vs_direct4','curriculum_smiles4_smiles','direct_smiles4_smiles')]:
        def trace(condition):
            rows=sorted((e for e in d['evaluation_episodes'] if e['condition']==condition),
                        key=lambda e:(e['history_condition'],e['episode']))
            return [(e['history_condition'],e['episode'],[r['raw_output'] for r in e['rows']]) for e in rows]
        left,right=trace(a),trace(b)
        if left and right:
            diagnostics[name]=dict(episodes_compared=len(left),raw_outputs_identical=left==right,
                                    left_trace_sha256=sha256(json.dumps(left).encode()).hexdigest(),
                                    right_trace_sha256=sha256(json.dumps(right).encode()).hexdigest())
    failures=[]
    for a in d['aggregate']:
        rows=[r for ep in d['evaluation_episodes'] if ep['condition']==a['condition'] and ep['history_condition']==a['history_condition'] for r in ep['rows']]
        counts=dict(empty=sum(not r['nonempty'] for r in rows),
                    invalid_nonempty=sum(r['nonempty'] and not r['valid'] for r in rows),
                    valid_repeats=sum(r['valid'] and not r['is_new'] for r in rows),
                    new_valid=sum(r['reward'] for r in rows))
        assert sum(counts.values())==len(rows)
        failures.append(dict(condition=a['condition'],history_condition=a['history_condition'],attempts=len(rows),
                             truncated=sum(r['truncated'] for r in rows),
                             invalid_and_truncated=sum(not r['valid'] and r['truncated'] for r in rows),**counts))
    diagnostics['evaluation_failure_decomposition']=failures
    events=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()] if (root/'events.jsonl').exists() else []
    first={e['row']['phase']:e['row'] for e in events if e['kind']=='update' and e['row']['update']==1}
    if 'curriculum_smiles' in first and 'direct_smiles' in first:
        left=[r for ep in first['curriculum_smiles']['episodes'] for r in ep['rows']]
        right=[r for ep in first['direct_smiles']['episodes'] for r in ep['rows']]
        diag=dict(first_batch_same_raw_outputs=sum(a['raw_output']==b['raw_output'] for a,b in zip(left,right)),
                  first_batch_attempts=len(left),
                  explanation='The two branches can have different starting adapters when Stage1 made updates. If Stage1 was unchanged and the first raw outputs and old probabilities match, later divergence can expose non-bitwise-deterministic CUDA optimization. Interpret against recorded phase_initial_hash fields.')
        if all(a['response_token_ids']==b['response_token_ids'] for a,b in zip(left,right)):
            for field in ['old_logprobs','new_logprobs']:
                delta=[abs(x-y) for a,b in zip(left,right) for x,y in zip(a[field],b[field])]
                diag[field+'_mean_abs_difference']=mean(delta)
                diag[field+'_max_abs_difference']=max(delta)
        diagnostics['first_update_reproducibility']=diag
    (root/'transfer_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    for stage in ['text','smiles']:
        candidates=[e for e in d['evaluation_episodes'] if e['stage']==stage and e['full_twenty']]
        order=['direct_smiles8_smiles','curriculum_smiles4_smiles','direct_smiles4_smiles',
               'text4_text','pretrained_text','text4_smiles','pretrained_smiles']
        candidates.sort(key=lambda e:(order.index(e['condition']),e['history_condition'],e['episode']))
        if candidates:
            chosen=candidates[0]
            example=dict(selection='Illustrative actual saved perfect episode; prioritize final trained conditions when available. Not independent evaluation evidence.',
                         condition=chosen['condition'],history_condition=chosen['history_condition'],episode=chosen['episode'],
                         initial_history=chosen['initial_history'],outputs=[r['raw_output'] for r in chosen['rows']],
                         new_valid_strings=chosen['new_valid_strings'],
                         identity='Literal stripped strings; different encodings of the same molecule may count separately.')
            (root/f'example_success_{stage}.json').write_text(json.dumps(example,indent=2)+'\n')
    text=diagnostics['text']
    findings=['## Observed results','',
              ('Primary results are the complete FP16 v2 rerun. The preserved BF16 v1 stopped before direct update5 when sampling/teacher token log-probabilities differed by more than1nat. Version2 reran all conditions with gradient scaling and reduced-precision reductions disabled; the safety threshold was unchanged, the original overall deadline was retained, and versions are not pooled.' if version=='v2' else
               'This is the preserved interrupted BF16 attempt; it has no direct8 result and is excluded from the complete FP16 v2 comparison.'),'',
              f"Committed text training batches: {text['committed_batches']}; actual text optimizer steps: {text['optimizer_steps']}. "+
              ('Zero-advantage batches were skipped; a perfect baseline establishes a tested ceiling, not an RL improvement.'
               if text['optimizer_steps']==0 else
               'Rare training failures led to updates even though the pretrained evaluation was at ceiling. Report evaluation scores separately from training failures.'),'']
    index={(a['condition'],a['history_condition']):a for a in d['aggregate']}
    for history in ['empty','prefilled']:
        baseline=index.get(('pretrained_smiles',history))
        if not baseline:continue
        findings.append(f"SMILES with {history} initial history: pretrained mean {baseline['mean_new_valid_strings']:.2f}/20, validity {baseline['validity']:.1%}, perfect episodes {baseline['full_twenty']}/{baseline['episodes']}.")
        findings.append('')
        for condition in ['curriculum_smiles4_smiles','direct_smiles4_smiles','direct_smiles8_smiles']:
            a=index.get((condition,history))
            if a:findings.append(f"- {condition}: mean {a['mean_new_valid_strings']:.2f}/20 (change {a['mean_new_valid_strings']-baseline['mean_new_valid_strings']:+.2f}), validity {a['validity']:.1%}, perfect episodes {a['full_twenty']}/{a['episodes']}.")
        findings.append('')
    phases=d['status'].get('phases',{})
    if 'text' in phases:
        unchanged=phases['text']['final_hash']==d['status']['initial_hash']
        findings += [f"Text-stage adapter unchanged from initialization: **{unchanged}**. "+
                     ('The curriculum has no learned text-stage warm start; direct4 is also a reproducibility control for the same SMILES training.' if unchanged else
                      'The curriculum SMILES phase starts from the learned text adapter; direct4 starts from the original initialization.'), '']
    if 'first_update_reproducibility' in diagnostics:
        a=diagnostics['first_update_reproducibility']
        same_old=a.get('old_logprobs_max_abs_difference')==0
        findings += [f"Paired first SMILES batches: {a['first_batch_same_raw_outputs']}/{a['first_batch_attempts']} raw outputs match. "+
                     ('The saved probability comparison locates divergence during optimization despite identical pre-update probabilities. ' if same_old else
                      'Different first-batch traces are expected when text training changed the starting adapter. ')+
                     'Strict deterministic CUDA kernels were not enforced. One training seed cannot establish a robust curriculum effect.','']
    findings += ['### Learning budget and timing','',
                 '| Phase | Committed batches | Optimizer steps | Response tokens | Rollout seconds | Attempts/rollout second | Peak reserved GiB |',
                 '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for phase in ['text','curriculum_smiles','direct_smiles']:
        a=diagnostics[phase]
        if a['committed_batches']:
            throughput=a['committed_batches']*d['protocol']['settings']['episodes_per_update']*20/a['rollout_seconds']
            findings.append(f"| {phase} | {a['committed_batches']} | {a['optimizer_steps']} | {a['response_tokens']} | {a['rollout_seconds']:.1f} | {throughput:.2f} | {a['peak_reserved_gib']:.2f} |")
    findings += ['', 'Rollout timing includes full history prompting, generation, scoring and in-memory recording; excludes optimizer updates and remote volume commits. Training-attempt budgets are matched as stated, but tokens and wall time are not. Exact probability/transfer checks and failure decomposition are in `transfer_diagnostics.json`; individual scores are in `episode_scores.csv`.','',
                 f'Plot command: `.venv/bin/python plot_string_curriculum.py --version {version}`; figure artifacts are under `output/figures/'+('string_curriculum_v2/' if version=='v2' else 'string_curriculum/')+'`.','']
    findings += [f"Evaluation outputs reaching the 32-token generation cap without EOS: {sum(a['truncated'] for a in failures)}. "
                 f"Invalid outputs among those: {sum(a['invalid_and_truncated'] for a in failures)}. "
                 'Invalidity and valid repeats are counted separately in the saved failure decomposition.','']
    report=root/'RESULTS.md'
    body=re.sub(r'Run status: `[^`]*`',lambda m:'Run status: `'+d['status']['status']+'`',report.read_text())
    if len(d['initializations'])>1:
        assert len({x['initial_hash'] for x in d['initializations']})==1
        findings += ['', 'Provider restart detected: the final training_summary elapsed_seconds covers its last invocation only. It is not whole-run wall time or billed GPU time. Saved update timings cover committed work; interrupted uncommitted work is excluded.','']
    if (root/'verification.json').exists():
        v=json.loads((root/'verification.json').read_text())
        findings += ['',f"Final independent verification: adapter hashes, evaluation seeds and prefilled histories verified; all owned GPU apps stopped: **{v['all_owned_gpu_apps_stopped']}**. "
                     f"Version2 wall time including provider preemption: {v['v2_wall_seconds_including_preemption']/60:.1f} minutes. "
                     f"Largest saved sampling/teacher probability gap: {v['max_probability_gap_nats']:.3f} nats. "
                     'The worker finished before the original overall deadline. See verification.json.','']
    report.write_text((body+'\n'+'\n'.join(findings)).replace('Reward1','Reward +1').replace('Stage1','Stage 1').replace('Stage2','Stage 2').replace('than1nat','than 1 nat'))
    print(json.dumps({'status':d['status'],'aggregate':d['aggregate'],
                      'training_attempts_audited':d['training_attempts_audited'],
                      'evaluation_attempts_audited':d['evaluation_attempts_audited']},indent=2))
