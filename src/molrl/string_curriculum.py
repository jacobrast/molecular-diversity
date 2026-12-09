"""Sequential literal-string uniqueness. Molecular identity is deliberately deferred."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path
import random

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
RUN_NAME = 'sequential-string-curriculum-20261117-v2'
BUDGET = 20
STAGES = ('text', 'smiles')
PREFILLS = {
    'text': ['1', '2', '3', 'red', 'blue', 'cat', 'dog', 'x7', 'hello', 'triangle', 'banana', 'moon'],
    'smiles': ['C', 'CC', 'CCC', 'O', 'N', 'CO', 'CN', 'CCO', 'CCN', 'C1CC1', 'c1ccccc1', 'O=C=O'],
}


def prompt(stage, history, evaluation=False):
    if stage not in STAGES:
        raise ValueError(stage)
    if stage == 'text':
        opening = ('Return one new nonempty text item. Any text, number, or nonsense is acceptable.'
                   if not evaluation else
                   'Give one nonempty string that has not appeared in the previous outputs. Any content is allowed, including a number or nonsense.')
    else:
        opening = ('Return one valid SMILES string that does not exactly match any previous output.'
                   if not evaluation else
                   'Give one RDKit-valid SMILES string absent from the previous outputs.')
        opening += ' Different valid SMILES strings for the same molecule are accepted. No molecular-property constraints apply.'
    return (opening + '\nDo not repeat a previous output. Return only the next item, without a heading, quotation marks, explanation, or list label.'
            '\nThe complete previous-output history is shown as a JSON array. Whitespace around an output is ignored for matching.'
            '\nPrevious outputs: ' + json.dumps(list(history), ensure_ascii=True) + '\nNext item:')


def score(raw, history, stage):
    if stage not in STAGES:
        raise ValueError(stage)
    key = raw.strip()
    is_new = bool(key) and key not in {old.strip() for old in history}
    valid = bool(key)
    error = None if valid else 'empty output'
    if stage == 'smiles' and key:
        from rdkit import Chem, rdBase
        try:
            if any(c.isspace() for c in key):
                raise ValueError('Internal whitespace or multiple lines are not one SMILES string')
            params = Chem.SmilesParserParams()
            params.parseName = False
            params.allowCXSMILES = False
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(key, params)
            valid = mol is not None and mol.GetNumAtoms() > 0
            if not valid:
                error = 'RDKit parse/sanitization failure'
        except Exception as exc:
            valid = False
            error = f'{type(exc).__name__}: {exc}'
    return dict(identity=key, nonempty=bool(key), is_new=is_new, valid=valid,
                reward=float(valid and is_new), validation_error=error)


def initial_history(stage, seed, size=4):
    return random.Random(seed).sample(PREFILLS[stage], size)


def episode_summary(rows, initial):
    assert len(rows) == BUDGET
    return dict(attempts=BUDGET, initial_history=list(initial),
                unique_nonempty_strings=len({r['identity'] for r in rows if r['nonempty']}),
                unique_valid_strings=len({r['identity'] for r in rows if r['valid']}),
                new_valid_strings=int(sum(r['reward'] for r in rows)),
                nonempty_rate=sum(r['nonempty'] for r in rows)/BUDGET,
                validity_rate=sum(r['valid'] for r in rows)/BUDGET,
                full_twenty=sum(r['reward'] for r in rows) == BUDGET)


def advantages(rewards):
    """Undiscounted returns, other-episode baseline, fixed horizon scale; no std."""
    if len(rewards) < 2 or any(len(row) != BUDGET for row in rewards):
        raise ValueError('Need >=2 independent twenty-attempt episodes.')
    returns = [[sum(row[t:]) for t in range(BUDGET)] for row in rewards]
    return [[(returns[i][t] - sum(returns[j][t] for j in range(len(rewards)) if j != i)/(len(rewards)-1))/BUDGET
             for t in range(BUDGET)] for i in range(len(rewards))]


def prepare(root, output, deadline_utc=None):
    root, output = Path(root), Path(output)
    path = output/'protocol.json'
    if path.exists():
        return json.loads(path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    source = ['src/molrl/string_curriculum.py', 'src/molrl/string_curriculum_train.py',
              'src/molrl/string_curriculum_analysis.py', 'modal_string_curriculum.py']
    p = dict(run_name=RUN_NAME, created_at_utc=now.isoformat(),
             deadline_utc=deadline_utc or (now+timedelta(minutes=40)).isoformat(), model=MODEL, revision=REVISION,
             seed=8041100, evaluation_seed=80470000,
             settings=dict(text_updates=4, curriculum_smiles_updates=4, direct_smiles_updates=8,
                           episodes_per_update=4, attempts_per_episode=BUDGET, epochs=2, microbatch=2,
                           learning_rate=1e-4, rank=8, alpha=16, clip=.2, grad_clip=1.,
                           entropy_coefficient=0., reference_kl_coefficient=0., weight_decay=0.,
                           max_new_tokens=32, temperature=1., top_p=1., top_k=0, precision='FP16',
                           gradient_scaler_initial_scale=1024., fp16_reduced_precision_reduction=False),
             evaluation=dict(episodes_per_history_condition=4, history_conditions=['empty', 'prefilled'],
                             prefilled_size=4, held_out_prompt_wording=True),
             phases=[dict(name='text', stage='text', updates=4, reset=False),
                     dict(name='curriculum_smiles', stage='smiles', updates=4, reset=False),
                     dict(name='direct_smiles', stage='smiles', updates=8, reset=True)],
             identity='Exact entire decoded output after str.strip(); case, internal whitespace and all content remain significant. No numbering removal, SMILES extraction, canonicalization or scaffolds.',
             reward='1 for a nonempty unseen string in text; 1 for a valid unseen SMILES string in smiles. Empty, repeat or invalid SMILES reward0. Invalid outputs remain visible in the full history and consume attempts.',
             validation='RDKit parse and sanitize whole stripped string with parseName=False and allowCXSMILES=False; require at least one atom. Different encodings of the same molecule remain distinct.',
             training_history='Empty at episode start; full ordered raw output history, including failures and repeats, appended after every attempt; no truncation.',
             optimization='Critic-free PPO-style clipped token-ratio policy gradient. Each molecule receives its twenty-step undiscounted return-to-go minus mean returns from the other independent episodes at the same position, divided by the fixed horizon20. Sum response-token losses and average across actions. No within-group std normalization. All-zero advantages skip optimizer steps.',
             comparison='Curriculum4+4 versus direct4 (same SMILES attempts) and direct8 (same total rollout-attempt budget). Token counts and elapsed time differ and are reported; not exact equal compute.',
             compute=dict(gpu='A10', max_workers=1, hard_timeout_seconds=2400, no_downloads=True),
             limitations=['One training seed and four evaluation episodes per history condition: integration pilot, not significance evidence.',
                          'Fresh FP16 rerun after the preserved BF16v1 stopped at a sampling/teacher probability safety check before direct update5. All conditions rerun; do not pool versions. The original overall deadline is retained.',
                          'Stage1 may already be at ceiling; zero-advantage updates are recorded rather than presented as learning.',
                          'No chemistry validity in text stage; no molecular identity or usefulness claim in either stage.',
                          'No semantic equivalence, canonical molecule or scaffold counts in this study.',
                          '20 sequential calls, not the earlier joint20-line completion experiment.',
                          'Saved committed attempts exclude any discarded work from provider preemption.'],
             source_sha256={name:sha256((root/name).read_bytes()).hexdigest() for name in source})
    path.write_text(json.dumps(p, indent=2)+'\n')
    for name in source:
        dest=output/'frozen_source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((root/name).read_bytes())
    return p
