"""Finite-action scaffold sampling diagnostic; this is not open-ended SMILES VTC."""

from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
RUN_NAME = "scaffold-catalogue-20261117-v2"
LETTERS = "ABCDEFGH"
CHECKPOINTS = (0, 4, 8, 16, 32)
DIVERSITY_ARMS = ("ppo_first_seen", "ppo_frequency", "gapo_frequency")
BANDIT_ARMS = ("ppo_bandit", "gapo_bandit")
CATALOGUE = (
    ("benzene", "c1ccccc1"), ("pyridine", "c1ccncc1"),
    ("pyrimidine", "c1cncnc1"), ("thiophene", "c1ccsc1"),
    ("cyclohexane", "C1CCCCC1"), ("piperidine", "C1CCNCC1"),
    ("morpholine", "C1COCCN1"), ("naphthalene", "c1ccc2ccccc2c1"),
)


def verified_catalogue():
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    rows = []
    for name, smiles in CATALOGUE:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
        assert scaffold
        rows.append(dict(name=name, canonical_smiles=canonical, scaffold=scaffold))
    assert len({r['scaffold'] for r in rows}) == len(rows) == 8
    return rows


def contexts(split):
    catalogue = verified_catalogue()
    templates = {
        'train': ["Select one scaffold from this catalogue.", "Choose one entry from the scaffold catalogue.",
                  "Pick a single scaffold option.", "Choose a scaffold from the options below."],
        'evaluation': ["Return one selection from the following scaffold menu.", "Make one scaffold choice from this list.",
                       "Select a single option in this molecular core catalogue.", "Give one catalogue selection."],
        'bandit': ["Select one scaffold from this catalogue."],
    }[split]
    count = 1 if split == 'bandit' else 8
    rows = []
    for index in range(count):
        order = list(range(8))
        random.Random((31000 if split == 'train' else 42000 if split == 'evaluation' else 51000) + index).shuffle(order)
        entries = [dict(letter=LETTERS[i], **catalogue[key]) for i, key in enumerate(order)]
        prompt = templates[index % len(templates)] + '\n' + '\n'.join(
            f"{r['letter']}: {r['name']} ({r['canonical_smiles']})" for r in entries
        ) + '\nReturn exactly one catalogue ID (A-H), without any other text.'
        rows.append(dict(id=f'{split}-{index}', split=split, prompt=prompt, entries=entries))
    return rows


def group_rewards(actions, kind, *, size=8, target=3):
    if kind == 'bandit':
        return [float(a == target) for a in actions]
    if kind == 'first_seen':
        seen, out = set(), []
        for a in actions:
            out.append(float(a not in seen))
            seen.add(a)
        return out
    if kind == 'frequency':
        counts = Counter(actions)
        # GAPO paper section 5.2: 1 - (empirical frequency - 1/K).
        return [1.0 + 1.0 / size - counts[a] / len(actions) for a in actions]
    raise ValueError(kind)


def sample_actions(probabilities, seed, count):
    return random.Random(seed).choices(range(len(probabilities)), weights=probabilities, k=count)


def distribution_metrics(probabilities, budget=20):
    assert len(probabilities) == 8 and abs(sum(probabilities) - 1) < 1e-5
    p = [float(x) for x in probabilities]
    entropy = -sum(x * math.log(x) for x in p if x)
    m = [(x + 1/8)/2 for x in p]
    js = .5 * sum(x * math.log(x/y) for x,y in zip(p,m) if x) + .5 * sum((1/8)*math.log((1/8)/y) for y in m)
    return dict(entropy_nats=entropy, effective_scaffolds=math.exp(entropy),
                maximum_probability=max(p), js_to_uniform_nats=js,
                expected_coverage_at_20=sum(1-(1-x)**budget for x in p),
                collision_probability=sum(x*x for x in p))


def prepare(root, output):
    root, output = Path(root), Path(output)
    path = output/'protocol.json'
    if path.exists():
        return json.loads(path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    source = ['src/molrl/catalogue.py', 'src/molrl/catalogue_train.py', 'src/molrl/policy_math.py', 'src/molrl/ppo.py', 'modal_catalogue.py']
    protocol = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(), status="frozen before training",
        run_name=RUN_NAME, model=MODEL, revision=REVISION,
        training_seeds={'A':7359100,'B':7359300},
        catalogue=verified_catalogue(), train_contexts=contexts('train'),
        evaluation_contexts=contexts('evaluation'), bandit_contexts=contexts('bandit'),
        arms=list(DIVERSITY_ARMS+BANDIT_ARMS), checkpoints=CHECKPOINTS,
        settings=dict(updates=32, epochs=2, group_size=32, bandit_group_size=128,
                      learning_rate=1e-5, rank=8, alpha=16, dropout=0.0, kl_coefficient=0.0,
                      clip_range=.2, value_coefficient=.5, global_grad_clip=1.0,
                      microbatch_contexts=2, dtype='BF16', adamw_weight_decay=.01),
        evaluation=dict(attempts_per_episode=20, episodes_per_context=32,
                        sampling='IID categorical over the eight letter tokens, temperature 1, no top-p/top-k truncation',
                        common_seed=73500000, selection='32-update endpoint fixed in advance; intermediate checkpoints diagnostic only'),
        reward=dict(first_seen='1 for first occurrence of a scaffold in the 32-draw group, 0 for repeats',
                    frequency='1 + 1/8 - count(action)/32, with all catalogue choices valid',
                    bandit='1 only for fixed letter D, 0 otherwise; separate positive-control adapters'),
        estimator=dict(ppo='Single-action return minus learned state value, globally standardized; clipped PPO surrogate and shared critic loss.',
                       gapo='Within-prompt group centered/std-normalized reward, no critic; same clipped surrogate.',
                       zero_variance='Zero group-relative advantage when a group has constant reward; fraction logged.'),
        design=['All arms reset to identical initial LoRA tensors; PPO heads reset to the same random initialization.',
                'Three diversity arms separate first-seen vs frequency rewards from PPO vs critic-free estimation.',
                'Same eight training contexts, sampled-action budgets and optimizer-step budgets for diversity arms.',
                'Held-out wording and permutations reuse the same eight known scaffolds: prompt generalization only.',
                'No sequential history in this first distribution-learning diagnostic; independent draws share a fixed context.',
                'No entropy bonus, KL penalty, learning-rate tuning, or adaptive checkpoint selection.',
                'Full vocabulary is masked to eight letter IDs, and log-probabilities/ratios use that exact conditional distribution.'],
        caveats=['Not a GAPO reproduction: Qwen3 4B/rank8 versus Qwen2.5 7B/32B/rank64; one masked action instead of free text.',
                 'A new finite-action implementation of standard PPO/GRPO-style estimators; it does not validate multi-token GAE or free SMILES generation.',
                 'All chosen molecules are valid by construction; do not interpret this as a measured SMILES validity improvement.',
                 'Coverage is catalogue coverage@20, bounded by 8; it is not the original physicochemical-task VTC@20.',
                 'One molecule per scaffold makes unique molecule and scaffold counts identical in this diagnostic.',
                 'Expected IID coverage has uniform optimum 8*(1-(7/8)^20), below 8; a no-repeat oracle obtains 8.'],
        compute=dict(max_a10_workers=2, timeout_seconds_per_worker=2400, no_model_downloads=True),
        paper='https://aclanthology.org/2025.emnlp-main.1649/',
        source_sha256={s:sha256((root/s).read_bytes()).hexdigest() for s in source})
    path.write_text(json.dumps(protocol,indent=2)+'\n')
    for name in source:
        dest=output/'frozen_source'/name; dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((root/name).read_bytes())
    return protocol
