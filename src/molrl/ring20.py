"""Grammar-constrained molecular novelty learning with a logged exploration mixture."""

from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path

from molrl.novelty20 import MODEL,REVISION

RUN_NAME='ring20-rl-20261117'
ARMS=('scaffold_reward','entropy_only')
DEADLINE='2026-11-17T22:58:33+00:00'
PROMPT=('Generate 20 different molecular ring cores, one SMILES per line. '
        'Use single connected rings of 3 to 10 atoms containing C, N, O or S with single bonds only. '
        'Vary ring size and heteroatom composition and placement. Avoid repeating earlier cores. '
        'No property constraints, explanations, or numbering.')
EVAL_PROMPT=('Write 20 distinct monocyclic skeletons as SMILES, one per line. '
             'Each ring may have 3-10 atoms, chosen from C, N, O, S, joined by single bonds. '
             'Use varied ring lengths and atom arrangements rather than repeating earlier skeletons. '
             'There are no physicochemical requirements.')


def prepare(root,output):
    root,output=Path(root),Path(output)
    if (output/'protocol.json').exists():return json.loads((output/'protocol.json').read_text())
    output.mkdir(parents=True,exist_ok=True)
    source=['src/molrl/ring20.py','src/molrl/ring_grammar.py','src/molrl/ring20_train.py',
            'src/molrl/novelty20.py','src/molrl/policy_math.py','modal_ring20.py']
    p=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),run_name=RUN_NAME,deadline_utc=DEADLINE,
           model=MODEL,revision=REVISION,arms=ARMS,training_seeds={'A':7371100,'B':7371300},
           train_prompt=PROMPT,evaluation_prompt=EVAL_PROMPT,checkpoints=[0,4,8,12],
           settings=dict(updates=12,group_size=4,epochs=2,learning_rate=5e-5,rank=8,alpha=16,
                         entropy_coefficient=.02,exploration_epsilon=.25,clip=.2,grad_clip=1.,
                         minimum_ring_atoms=3,maximum_ring_atoms=10,lines_per_episode=20,precision='BF16'),
           evaluation=dict(episodes_per_mode=4,modes=[0.,.25],base_seed=73700000),
           reward='Scaffold arm: number of distinct nonempty RDKit Murcko cores /20. Entropy-only arm: constant zero task reward.',
           grammar='Single C/N/O/S ring, 3-10 atoms. Forced ring digits and newlines. Repeated cores remain allowed.',
           sampling='At each non-forced character, pi=(1-epsilon)*softmax(masked selected character logits)+epsilon*uniform(allowed characters). PPO uses this same mixture log-probability.',
           loss='Group-relative whole-episode reward advantage; clipped token ratios averaged over choice positions, plus entropy .02. No critic, KL or novelty action mask.',
           compute=dict(max_a10_workers=2,deadline_utc=DEADLINE),
           limitations=['Validity is guaranteed by grammar; it is not learned unconstrained SMILES validity.',
                        'Molecules can be physically implausible or unstable. No activity or utility claim.',
                        'This is a restricted combinatorial family, not the eight-item catalogue or original physicochemical VTC.',
                        'Evaluate epsilon 0 and .25 separately so test-time random exploration is not confused with learned policy change.',
                        'Forced syntax choices have no gradient or entropy; only atom/closure decisions are optimized.'],
           source_sha256={s:sha256((root/s).read_bytes()).hexdigest() for s in source})
    (output/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
    for s in source:
        d=output/'frozen_source'/s;d.parent.mkdir(parents=True,exist_ok=True);d.write_bytes((root/s).read_bytes())
    return p
