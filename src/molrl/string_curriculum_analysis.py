"""Re-score every literal-string attempt and reconstruct the complete prompt histories."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from molrl.string_curriculum import prompt, score, episode_summary, advantages, BUDGET


def audit_episode(ep,evaluation):
    history=list(ep['initial_history'])
    assert len(ep['rows'])==BUDGET
    for i,row in enumerate(ep['rows']):
        assert row['attempt']==i+1 and row['history_before']==history
        assert row['prompt']==prompt(ep['stage'],history,evaluation)
        fresh=score(row['raw_output'],history,ep['stage'])
        assert all(row[k]==v for k,v in fresh.items())
        assert len(row['sampling_logprobs'])==row['response_tokens']==len(row['response_token_ids'])
        assert len(row['prompt_token_ids'])==row['prompt_tokens']
        assert all(math.isfinite(x) and x<=1e-5 for x in row['sampling_logprobs'])
        history.append(row['raw_output'])
    assert all(ep[k]==v for k,v in episode_summary(ep['rows'],ep['initial_history']).items())


def summarize(root):
    root=Path(root);p=json.loads((root/'protocol.json').read_text())
    assert all(sha256((root/'frozen_source'/name).read_bytes()).hexdigest()==digest for name,digest in p['source_sha256'].items())
    episodes=[];training=[];seen=set();initializations=[]
    events=root/'events.jsonl'
    if events.exists():
        for line in events.read_text().splitlines():
            event=json.loads(line)
            if event['kind']=='initialization':initializations.append(event)
            if event['kind']!='update':continue
            row=event['row'];key=(row['phase'],row['update'])
            assert key not in seen;seen.add(key)
            for ep in row['episodes']:audit_episode(ep,False)
            adv=advantages([[r['reward'] for r in e['rows']] for e in row['episodes']])
            for i,ep in enumerate(row['episodes']):
                for j,r in enumerate(ep['rows']):
                    assert abs(r['advantage']-adv[i][j])<1e-8
                    assert len(r['old_logprobs'])==len(r['new_logprobs'])==r['response_tokens']
                    assert all(math.isfinite(x) and x<=1e-4 for x in r['old_logprobs']+r['new_logprobs'])
            assert row['zero_advantage']==all(a==0 for x in adv for a in x)
            assert row['optimizer_steps']==(0 if row['zero_advantage'] else p['settings']['epochs'])
            training.append({k:v for k,v in row.items() if k!='episodes'})
    for file in sorted((root/'evaluation').glob('*/*.json')):
        for ep in json.loads(file.read_text()):audit_episode(ep,True);episodes.append(ep)
    groups=defaultdict(list)
    for ep in episodes:groups[(ep['condition'],ep['history_condition'])].append(ep)
    aggregate=[]
    for (condition,history),rows in sorted(groups.items()):
        aggregate.append(dict(condition=condition,history_condition=history,stage=rows[0]['stage'],episodes=len(rows),
                              attempts=BUDGET*len(rows),mean_new_valid_strings=mean(r['new_valid_strings'] for r in rows),
                              mean_unique_nonempty_strings=mean(r['unique_nonempty_strings'] for r in rows),
                              mean_unique_valid_strings=mean(r['unique_valid_strings'] for r in rows),
                              validity=mean(r['validity_rate'] for r in rows),
                              full_twenty=sum(r['full_twenty'] for r in rows),
                              full_twenty_fraction=mean(r['full_twenty'] for r in rows),
                              best=max(r['new_valid_strings'] for r in rows),
                              global_unique_valid_strings=len({a['identity'] for r in rows for a in r['rows'] if a['valid']})))
    summary_path=root/'training_summary.json'
    status=json.loads(summary_path.read_text()) if summary_path.exists() else {'status':'running or interrupted; no final summary'}
    result=dict(protocol=p,status=status,initializations=initializations,aggregate=aggregate,training_diagnostics=training,
                evaluation_episodes=episodes,training_attempts_audited=len(training)*p['settings']['episodes_per_update']*BUDGET,
                evaluation_attempts_audited=len(episodes)*BUDGET)
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Sequential text → literal SMILES curriculum','',
           'Twenty sequential attempts, each shown the complete ordered raw output history. Reward1 means an unseen nonempty text string in Stage1 or an unseen valid SMILES string in Stage2. Exact identity is str.strip(); equivalent molecular encodings count separately. No canonicalization, scaffold, physicochemical or therapeutic claim.','',
           'The pretrained baseline is evaluated first. Four text updates precede four SMILES updates in the curriculum. A separate reset-to-pretrained SMILES arm is evaluated after four and eight updates. Direct4 matches SMILES rollout attempts; direct8 matches total rollout attempts. Actual tokens and GPU time differ; this is not an exact equal-compute study. All-zero advantages skip optimizer updates and are not presented as learning.','',
           'Evaluation uses held-out prompt wording, with empty histories and a separate stress condition containing four pre-existing strings. The main score is the number of new valid strings relative to that initial history. Unique generated strings is also reported: a string already in the initial history can be unique within the new outputs but receives no novelty reward.','',
           '| Condition | Initial history | Episodes | Mean new valid strings /20 | Mean unique strings /20 | Validity | Perfect episodes |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for a in aggregate:
        lines.append(f"| {a['condition']} | {a['history_condition']} | {a['episodes']} | {a['mean_new_valid_strings']:.2f} | {a['mean_unique_nonempty_strings']:.2f} | {a['validity']:.1%} | {a['full_twenty']}/{a['episodes']} |")
    lines+=['','Text-stage validity means nonempty output; SMILES-stage validity means RDKit parsing and sanitization of the entire output, without name/CX extensions, internal whitespace, substring extraction, or list-label stripping. All invalid, empty and repeated outputs consume attempts and remain visible.','',
            'The update is critic-free PPO-style optimization with per-attempt returns-to-go and an other-episode baseline, using a fixed horizon divisor rather than group reward standard deviation. Response-token losses are summed per action and averaged across actions. There is no entropy bonus, reference KL or weight decay. Old probabilities are teacher-forced using the pre-update model; generation probabilities are independently saved, and their numerical discrepancy is measured. This is an independently implemented pilot, not a paper reproduction.','',
            f"Run status: `{status.get('status')}`. Audited committed training attempts: {result['training_attempts_audited']}; evaluation attempts: {result['evaluation_attempts_audited']}. One training seed; four episodes per condition. No significance or generalization claim beyond these prompts/histories.",'',
            'The initial model and decoding are pinned in protocol.json. Full prompts, rendered chat prompts, token IDs, raw outputs, scores, seeds, histories, sampling/teacher log-probabilities, returns-based advantages, clipping, gradient norms, timings and adapters are retained. Optimizer states remain on the Modal volume for recovery. Discarded work after preemption is outside committed attempt counts.','',
            'Rebuild with `.venv/bin/python analyze_string_curriculum.py`. Retrieve saved files using `.venv/bin/python fetch_string_curriculum.py` without launching a GPU. The one-shot GPU launcher has a forty-minute absolute deadline and a 2400-second hard timeout. Preserve an expired run and create a new run ID for any newly authorized continuation.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return result
