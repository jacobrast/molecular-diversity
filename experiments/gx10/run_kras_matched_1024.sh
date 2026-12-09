#!/usr/bin/env bash
set -euo pipefail

variant=update-4
expected_adapter_sha256=
trace_source=
expected_trace_sha256=
generation_seed=
nomination_rule=top-two
base=/home/jrast/gx10-qwen4b-benchmark-20261124
inputs=/srv/gx10-workspace/qwen-kras-two-gate-20261124
calibrated=/srv/gx10-results/4456b43b76404258ab34d962cb3ddd3c
runtime=/srv/gx10-results/58141480f2d14499b1c8e56c2699cfac
adapter=/srv/gx10-results/a317561709e64630bfe53755e2673f49/ppo/adapters/long_continuation/update-04
output=${GX10_OUTPUT_DIR:?Submit through gx10-job}
cd "$output"

export PATH="$runtime/tools/bin:$calibrated/.venv/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$inputs:$base/cot-src"
export XDG_CACHE_HOME="$output/.cache" HF_HOME="$output/.cache/huggingface"
export TMPDIR="$output/.cache" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$TMPDIR"

test -x "$runtime/tools/bin/unidock"
if [[ -z "$trace_source" && "$variant" != pretrained ]]; then
    test -r "$adapter/adapter_model.safetensors"
    if [[ -n "$expected_adapter_sha256" ]]; then
        printf '%s  %s\n' "$expected_adapter_sha256" "$adapter/adapter_model.safetensors" | sha256sum -c -
    fi
fi
if [[ -n "$expected_trace_sha256" ]]; then
    printf '%s  %s\n' "$expected_trace_sha256" "$trace_source" | sha256sum -c -
fi
(cd "$inputs" && sha256sum -c SHA256SUMS)
cp -a --reflink=auto "$calibrated/boltz-model-cache" "$output/"

cat > frozen_protocol.json <<'PROTOCOL'
{
  "prompt": "You are proposing small molecules for a computational docking benchmark on the human KRAS G12D switch-II pocket (PDB 7RPZ). Propose one valid, connected, neutral organic molecule, 250\u2013600 Da with at most 10 rotatable bonds. The goal is a lower Vina docking score and chemically distinct ways to fit the pocket. Use feedback to improve your proposals. Do not repeat earlier molecules or submit the reference MRTX1133. Return exactly one complete isomeric SMILES line, without explanation.\nEarlier proposals within this rollout (SMILES | feedback, lower score is better):\n",
  "rollouts_per_model": 16,
  "proposals_per_rollout": 64,
  "boltz_selection": {
    "fast_cutoff_inclusive": -9.0,
    "limit_per_rollout": 2,
    "rank_by": [
      "fast_score",
      "canonical_isomeric_smiles",
      "first_proposal_step"
    ],
    "diversity_rule": "At most one molecule per Murcko scaffold in a rollout. Acyclic molecules share one category.",
    "global_duplicate_policy": "Predict once per canonical isomeric SMILES, attribute the result to each nominating rollout.",
    "empty_slots": "Keep all 16 rollouts in the primary denominator."
  },
  "boltz_settings": {
    "name": "Boltz-2",
    "package": "2.2.1",
    "args": [
      "--model",
      "boltz2",
      "--accelerator",
      "gpu",
      "--devices",
      "1",
      "--seed",
      "703",
      "--recycling_steps",
      "10",
      "--diffusion_samples",
      "5",
      "--diffusion_samples_affinity",
      "5",
      "--max_parallel_samples",
      "5",
      "--no_kernels",
      "--num_workers",
      "0",
      "--preprocessing-threads",
      "2"
    ],
    "primary_field": "affinity_probability_binary",
    "secondary_field": "affinity_pred_value"
  },
  "boltz_template_sha256": "2fc50635fec150559ec7ab76b9c9775d97ee6ae8e298c4b711b3bd8d81c408e6",
  "qwen": {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "settings": {
      "updates": 8,
      "training_episodes_per_update": 8,
      "evaluation_episodes_per_task": 8,
      "queries": 16,
      "completion_cap": 96,
      "horizon": 4,
      "generation_batch": 16,
      "gradient_microbatch": 4,
      "learning_rate": 5e-05,
      "diversity_weight": 0.25,
      "diversity_proximity": 0.3,
      "family_similarity": 0.55
    },
    "evaluation_seed": 23112026
  },
  "controls": {
    "mrtx1133": {
      "version": 1,
      "sequences": [
        {
          "protein": {
            "id": "A",
            "sequence": "GMTEYKLVVVGADGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETSLLDILDTAGQEEYSAMRDQYMRTGEGFLLVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKSDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK",
            "msa": "empty"
          }
        },
        {
          "ligand": {
            "id": "B",
            "smiles": "C#Cc1c(F)ccc2cc(O)cc(-c3ncc4c(N5C[C@H]6CC[C@@H](C5)N6)nc(OC[C@@]56CCCN5C[C@H](F)C6)nc4c3F)c12"
          }
        },
        {
          "ligand": {
            "id": "C",
            "ccd": "GDP"
          }
        },
        {
          "ligand": {
            "id": "D",
            "ccd": "MG"
          }
        }
      ],
      "templates": [
        {
          "cif": "7RPZ_template_protein_only.cif",
          "chain_id": "A",
          "template_id": "A"
        }
      ],
      "properties": [
        {
          "affinity": {
            "binder": "B"
          }
        }
      ]
    },
    "chembl5418176": {
      "version": 1,
      "sequences": [
        {
          "protein": {
            "id": "A",
            "sequence": "GMTEYKLVVVGADGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETSLLDILDTAGQEEYSAMRDQYMRTGEGFLLVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKSDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK",
            "msa": "empty"
          }
        },
        {
          "ligand": {
            "id": "B",
            "smiles": "Nc1cc2ccccc2c(-c2c(Cl)cc3c(N4CC5CCC(C4)N5)nc(OC[C@@]45CCCN4C[C@H](F)C5)nc3c2F)n1"
          }
        },
        {
          "ligand": {
            "id": "C",
            "ccd": "GDP"
          }
        },
        {
          "ligand": {
            "id": "D",
            "ccd": "MG"
          }
        }
      ],
      "templates": [
        {
          "cif": "7RPZ_template_protein_only.cif",
          "chain_id": "A",
          "template_id": "A"
        }
      ],
      "properties": [
        {
          "affinity": {
            "binder": "B"
          }
        }
      ]
    },
    "chembl5418527": {
      "version": 1,
      "sequences": [
        {
          "protein": {
            "id": "A",
            "sequence": "GMTEYKLVVVGADGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETSLLDILDTAGQEEYSAMRDQYMRTGEGFLLVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKSDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK",
            "msa": "empty"
          }
        },
        {
          "ligand": {
            "id": "B",
            "smiles": "Cc1cc(N)nc(-c2c(Cl)cc3c(N4CC5CCC(C4)N5)nc(OC[C@@H]4CCCN4C)nc3c2F)c1C(F)(F)F"
          }
        },
        {
          "ligand": {
            "id": "C",
            "ccd": "GDP"
          }
        },
        {
          "ligand": {
            "id": "D",
            "ccd": "MG"
          }
        }
      ],
      "templates": [
        {
          "cif": "7RPZ_template_protein_only.cif",
          "chain_id": "A",
          "template_id": "A"
        }
      ],
      "properties": [
        {
          "affinity": {
            "binder": "B"
          }
        }
      ]
    },
    "chembl5424715": {
      "version": 1,
      "sequences": [
        {
          "protein": {
            "id": "A",
            "sequence": "GMTEYKLVVVGADGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETSLLDILDTAGQEEYSAMRDQYMRTGEGFLLVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKSDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK",
            "msa": "empty"
          }
        },
        {
          "ligand": {
            "id": "B",
            "smiles": "Cc1cc(N)nc(-c2c(Cl)cc3c(N4CCNC[C@@H]4C)nc(OC[C@@H]4CCCN4C)nc3c2F)c1C(F)(F)F"
          }
        },
        {
          "ligand": {
            "id": "C",
            "ccd": "GDP"
          }
        },
        {
          "ligand": {
            "id": "D",
            "ccd": "MG"
          }
        }
      ],
      "templates": [
        {
          "cif": "7RPZ_template_protein_only.cif",
          "chain_id": "A",
          "template_id": "A"
        }
      ],
      "properties": [
        {
          "affinity": {
            "binder": "B"
          }
        }
      ]
    },
    "chembl5430198": {
      "version": 1,
      "sequences": [
        {
          "protein": {
            "id": "A",
            "sequence": "GMTEYKLVVVGADGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETSLLDILDTAGQEEYSAMRDQYMRTGEGFLLVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKSDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK",
            "msa": "empty"
          }
        },
        {
          "ligand": {
            "id": "B",
            "smiles": "CN1CCC[C@H]1COc1nc(N2CC3CCC(C2)N3)c2cc(Cl)c(-c3ccc(F)c4sc(N)c(C#N)c34)c(F)c2n1"
          }
        },
        {
          "ligand": {
            "id": "C",
            "ccd": "GDP"
          }
        },
        {
          "ligand": {
            "id": "D",
            "ccd": "MG"
          }
        }
      ],
      "templates": [
        {
          "cif": "7RPZ_template_protein_only.cif",
          "chain_id": "A",
          "template_id": "A"
        }
      ],
      "properties": [
        {
          "affinity": {
            "binder": "B"
          }
        }
      ]
    },
    "chembl5431156": {
      "version": 1,
      "sequences": [
        {
          "protein": {
            "id": "A",
            "sequence": "GMTEYKLVVVGADGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETSLLDILDTAGQEEYSAMRDQYMRTGEGFLLVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKSDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK",
            "msa": "empty"
          }
        },
        {
          "ligand": {
            "id": "B",
            "smiles": "N#Cc1c(N)sc2c(F)ccc(-c3c(Cl)cc4c(N5CC6CCC(C5)N6)ncnc4c3F)c12"
          }
        },
        {
          "ligand": {
            "id": "C",
            "ccd": "GDP"
          }
        },
        {
          "ligand": {
            "id": "D",
            "ccd": "MG"
          }
        }
      ],
      "templates": [
        {
          "cif": "7RPZ_template_protein_only.cif",
          "chain_id": "A",
          "template_id": "A"
        }
      ],
      "properties": [
        {
          "affinity": {
            "binder": "B"
          }
        }
      ]
    }
  }
}
PROTOCOL

cat > frozen_benchmark.py <<'FROZEN'
# Frozen archived sampling, rollout, nomination and scoring definitions.
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import median
from time import perf_counter

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from docking_core import DockingBatcher

FINGERPRINTS = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
@lru_cache(maxsize=8192)
def structural_signature(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol), FINGERPRINTS.GetFingerprint(mol)

def introduces_family(candidate, prior, threshold):
    core, fingerprint_bits = structural_signature(candidate)
    for smiles in prior:
        other_core, other_bits = structural_signature(smiles)
        if (core and core == other_core) or DataStructs.TanimotoSimilarity(fingerprint_bits, other_bits) >= threshold:
            return False
    return True

class Policy:
    def __init__(self, model, tokenizer, settings):
        import torch
        from transformers import GenerationConfig

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.pad = tokenizer.pad_token_id
        eos = model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        self.generation = GenerationConfig(
            do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            max_new_tokens=settings["completion_cap"], pad_token_id=self.pad,
            eos_token_id=eos, use_cache=True,
        )

    def sample(self, prompts, seed, *, adapter_names=None):
        torch = self.torch
        torch.manual_seed(seed)
        rendered = [self.tokenizer.apply_chat_template([{"role": "user", "content": p}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
        encoded = self.tokenizer(rendered, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        width = encoded.input_ids.shape[1]
        adapter_kwargs = {} if adapter_names is None else {"adapter_names": adapter_names}
        with torch.inference_mode():
            outputs = self.model.generate(**encoded, generation_config=self.generation,
                                          use_model_defaults=False, **adapter_kwargs)
        prompt_ids = encoded.input_ids.tolist()
        lengths = encoded.attention_mask.sum(dim=1).tolist()
        result = []
        for prompt, ids, length, tokens in zip(prompts, prompt_ids, lengths, outputs[:, width:].tolist(), strict=True):
            end = next((i + 1 for i, token in enumerate(tokens) if token in self.eos), None)
            result.append({"prompt": prompt, "prompt_ids": ids[-length:], "response_ids": tokens[:end],
                           "raw": self.tokenizer.decode(tokens[:end], skip_special_tokens=True),
                           "truncated": end is None, "batch_rng_seed": seed})
        return result

def training_reward(score, cutoff, repeat):
    if score is None or repeat:
        return 0.0
    progress = min(1.0, max(0.0, (cutoff + 2.0 - score) / 3.0))
    return 0.05 + 0.95 * progress

class Rollouts:
    def __init__(self, policy, verifier, reference, prompt, *, batcher=None):
        from run_kras_docking_followup import feedback

        self.policy = policy
        self.docking = batcher or DockingBatcher(verifier, reference['connectivity'])
        self.prompt = prompt
        self.feedback = feedback

    def collect(self, count, depth, seed, cutoff, bonus=0.0, *, history_horizon=None, family_margin=0.5,
                before_scoring=None, after_step=None):
        chains = [[] for _ in range(count)]
        seen = [set() for _ in chains]
        families = [[] for _ in chains]
        timings = dict(generation_seconds=0.0, verifier_seconds=0.0, verifier_batches=0, new_verifier_inputs=0)
        batch_size = self.policy.settings['generation_batch']
        for step in range(1, depth + 1):
            started = perf_counter()
            start = ((step - 1) // history_horizon) * history_horizon if history_horizon else 0
            prompts = [self.prompt + ''.join(self.feedback(row) for row in chain[start:]) for chain in chains]
            responses = []
            for offset in range(0, count, batch_size):
                responses.extend(self.policy.sample(prompts[offset:offset + batch_size], seed + 1000 * step + offset))
            timings['generation_seconds'] += perf_counter() - started
            started = perf_counter()
            rows, n_inputs = self.docking.score(responses, before_scoring=before_scoring)
            timings['verifier_batches'] += bool(n_inputs)
            timings['new_verifier_inputs'] += n_inputs
            for chain, observed, near_family, row in zip(chains, seen, families, rows, strict=True):
                row['step'] = step
                key = row.get('canonical')
                row['repeat'] = key in observed
                if key:
                    observed.add(key)
                score = row['score']
                first = score is not None and not row['repeat'] and score <= cutoff + family_margin
                new_family = first and introduces_family(key, near_family, self.policy.settings['family_similarity'])
                if first:
                    near_family.append(key)
                row['task_reward'] = training_reward(score, cutoff, row['repeat'])
                row['new_near_family'] = new_family
                row['reward'] = row['task_reward'] + bonus * new_family
                chain.append(row)
            timings['verifier_seconds'] += perf_counter() - started
            if after_step is not None:
                after_step(step, chains, timings)
        return chains, timings

def nominate(chains, cutoff=-9.0):
    chosen = {}
    for rollout, chain in enumerate(chains, 1):
        qualified = (row for row in chain if row['score'] is not None and row['score'] <= cutoff)
        ordered = sorted(qualified, key=lambda row: (row['score'], row['canonical'], row['step']))
        scaffold_keys = set()
        for row in ordered:
            group = row['scaffold'] or '<acyclic>'
            if group in scaffold_keys:
                continue
            chosen.setdefault(rollout, []).append(row['canonical'])
            scaffold_keys.add(group)
            if len(scaffold_keys) == 2:
                break
    return chosen

def pool(proposals):
    sources = defaultdict(list)
    for model, nominations in proposals.items():
        for rollout, ligands in nominations.items():
            for ligand in ligands:
                sources[ligand].append((model, rollout))
    return dict(sorted(sources.items()))

def measure(chains, nominations, scores, cutoff):
    hits = {row["canonical"]: row["scaffold"] for chain in chains for row in chain
            if row["score"] is not None and row["score"] <= cutoff}
    values = [scores[s] for s in {s for group in nominations.values() for s in group}]
    return {
        "proposals": sum(map(len, chains)),
        "rollouts": len(chains),
        "scored_proposals": sum(r["score"] is not None for chain in chains for r in chain),
        "rollouts_with_fast_hit": sum(any(r["score"] is not None and r["score"] <= cutoff for r in chain)
                                      for chain in chains),
        "distinct_fast_hit_molecules": len(hits),
        "distinct_fast_hit_scaffolds": len(set(filter(None, hits.values()))),
        "nominated_rollouts": len(nominations),
        "distinct_screened": len(values),
        "boltz_hit_rollouts": sum(any(scores[s] >= .5 for s in row) for row in nominations.values()),
        "distinct_boltz_hits": sum(s >= .5 for s in values),
        "best_binder": max(values, default=None),
        "median_binder": median(values) if values else None,
        "invalid_and_unscored": dict(Counter(r["error"] for c in chains for r in c if "error" in r)),
    }
FROZEN

cat > benchmark.py <<'PYTHON'
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from random import Random
from time import monotonic
from unittest.mock import patch
import json
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from frozen_benchmark import Policy, Rollouts, measure, nominate, pool
from gated_ppo import read, write
import run_kras_docking_followup as docking


def predict(inputs, output, cli_args, cache=None):
    scores = {}
    cache = cache or output / 'boltz-model-cache'
    entries = list(inputs.items())
    for offset in range(0, len(entries), 9):
        batch = entries[offset:offset + 9]
        directory = output / 'boltz' / f'batch-{1 + offset // 9:02d}'
        requests = directory / 'inputs'
        requests.mkdir(parents=True)
        for name, config in batch:
            write(requests / f'{name}.yaml', config)
        started = monotonic()
        subprocess.run(
            ['boltz', 'predict', str(requests), '--out_dir', str(directory / 'output'),
             '--cache', str(cache), *cli_args],
            check=True,
            timeout=45 * 60,
        )
        predictions = directory / 'output/boltz_results_inputs/predictions'
        receipt = {}
        for name, _ in batch:
            result = read(predictions / name / f'affinity_{name}.json')
            if not 0 <= result['affinity_probability_binary'] <= 1:
                raise ValueError(f'Invalid binder score for {name}')
            if len(list((predictions / name).glob('*_model_*.cif'))) != 5:
                raise ValueError(f'Missing Boltz-2 predicted structures for {name}')
            receipt[name] = result
        scores.update(receipt)
        write(directory / 'receipt.json', receipt)
        elapsed = monotonic() - started
        print(f'MATCHED BOLTZ {len(scores)}/{len(entries)} complexes, last batch {elapsed:.1f}s', flush=True)
    return scores


NOMINATION_SEED = 781703
RESCORE_SEEDS = (381703, 391703)
ASTRA_TRACE_SHA256 = 'e6e937ae1bba4aa2c0b9fdec324e339c800c18c8ee4fd3c241c4c46b168b0e94'
POOLED_SHORTLIST_SIZE = 32
DOCKING_INPUTS = {
    'https://files.rcsb.org/download/7RPZ.pdb':
        ('7RPZ.pdb', '6dae3273f94ab03890b77a28c5440416da6df9065eae8e69cb19b35a17333dff'),
    'https://models.rcsb.org/v1/7rpz/ligand?label_asym_id=C&label_comp_id=6IC&encoding=sdf':
        ('7RPZ-6IC.sdf', '1329c5f4ececa39222cb3477f881ed494f89b79f22d212101341369f0668b761'),
}


def nominate_with_scaffold_sample(chains, cutoff):
    nominations = {}
    for step, chain in enumerate(chains, 1):
        ordered = sorted((row for row in chain if row['score'] is not None and row['score'] <= cutoff),
                         key=lambda row: (row['score'], row['canonical'], row['step']))
        if not ordered:
            continue
        best = ordered[0]
        alternatives = {}
        for row in ordered[1:]:
            if row['scaffold'] != best['scaffold']:
                alternatives.setdefault(row['scaffold'], row['canonical'])
        nominations[step] = [best['canonical']]
        if alternatives:
            scaffold = Random(NOMINATION_SEED + step).choice(sorted(alternatives))
            nominations[step].append(alternatives[scaffold])
    return nominations


def nominate_pooled(chains):
    best_by_molecule = {}
    for rollout, chain in enumerate(chains, 1):
        for row in chain:
            if row['score'] is None:
                continue
            molecule = row['canonical']
            entry = (row['score'], rollout, row['step'])
            if molecule not in best_by_molecule or entry < best_by_molecule[molecule]:
                best_by_molecule[molecule] = entry
    ranked = sorted(best_by_molecule, key=lambda key: (best_by_molecule[key][0], key))[:POOLED_SHORTLIST_SIZE]
    nominations = {}
    for molecule in ranked:
        _, rollout, _ = best_by_molecule[molecule]
        nominations.setdefault(rollout, []).append(molecule)
    docking_scores = {key: best_by_molecule[key][0] for key in ranked}
    return nominations, docking_scores


def confirm_best(payload, identifiers, probabilities, output, cli_args):
    names = sorted(identifiers, key=lambda name: (-probabilities[name], name))[:2]
    confirmations = {name: {'initial_score': probabilities[name], 'rescored': {}} for name in names}
    if not names:
        return confirmations
    panel = dict(sorted({name: payload[name] for name in ['mrtx1133', *names]}.items()))
    for seed in RESCORE_SEEDS:
        arguments = list(cli_args)
        arguments[arguments.index('--seed') + 1] = str(seed)
        scores = predict(panel, output / f'confirmation-{seed}', arguments, output / 'boltz-model-cache')
        if scores['mrtx1133']['affinity_probability_binary'] < 0.5:
            raise ValueError(f'Boltz-2 control failed on confirmation seed {seed}')
        for name in names:
            confirmations[name]['rescored'][str(seed)] = scores[name]['affinity_probability_binary']
    return confirmations


def generate_chains(variant, plan, base, adapter, output, cutoff):
    cfg = plan['qwen']
    downstream = read(base / 'inputs/downstream.json')
    if (downstream['model'], downstream['revision']) != (cfg['model'], cfg['revision']):
        raise ValueError('The GX10 model snapshot differs from the archived base model revision')
    if variant != 'pretrained':
        adapter_config = read(adapter / 'adapter_config.json')
        if (adapter_config['base_model_name_or_path'], adapter_config['revision']) != (cfg['model'], cfg['revision']):
            raise ValueError('The adapter does not use the archived Qwen model revision')
    provenance = dict(checkpoint=variant, model=cfg['model'], revision=cfg['revision'], torch=torch.__version__,
                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), dtype='bfloat16',
                      generation_seed=cfg['evaluation_seed'])
    if variant != 'pretrained':
        provenance.update(adapter_path=str(adapter),
                          adapter_sha256=sha256((adapter / 'adapter_model.safetensors').read_bytes()).hexdigest())
    write(output / 'provenance.json', provenance)
    print('MATCHED CONFIG ' + json.dumps(provenance), flush=True)

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = monotonic()
    engine = docking.DockingEngine()
    local_inputs = base / 'inputs/kras-frozen-receptor'

    def open_frozen_input(request, timeout):
        name, expected = DOCKING_INPUTS[request.full_url]
        data = (local_inputs / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'Frozen docking input checksum differs for {name}')
        return BytesIO(data)

    # Keep receptor preparation identical while serving its two immutable inputs locally.
    with patch.object(docking, 'urlopen', open_frozen_input):
        engine.initialize()
    reference = engine.reference()
    if reference['score'] > cutoff:
        raise ValueError('Uni-Dock reference failed the archived gate')
    print(f"MATCHED UNIDOCK CONTROL {reference['score']:.3f}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base / 'model', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base / 'model', local_files_only=True, dtype=torch.bfloat16,
                                                device_map={'': 'cuda'}, attn_implementation='sdpa')
    if variant != 'pretrained':
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    policy = Policy(model, tokenizer, cfg['settings'])
    sampler = Rollouts(policy, engine, reference, plan['prompt'])
    count, depth = plan['rollouts_per_model'], plan['proposals_per_rollout']

    def release_cuda():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        if free < 1024 ** 3:
            raise RuntimeError('Less than 1 GiB remains free for Uni-Dock')

    def progress(step, chains, timings):
        if step % 8 == 0:
            write(output / 'progress.json', dict(step=step, proposals=count * step, timings=timings))
            print(f'MATCHED QWEN {step}/{depth} proposals per search', flush=True)

    chains, timings = sampler.collect(count, depth, cfg['evaluation_seed'], cutoff,
                                      before_scoring=release_cuda, after_step=progress)
    write(output / 'rollouts.json', dict(chains=chains, timings=timings, reference=reference))
    generation_seconds = monotonic() - started
    del sampler, policy, model, tokenizer
    torch.cuda.empty_cache()
    return chains, reference['score'], provenance, generation_seconds


def main():
    variant, rule, trace_source, generation_seed = sys.argv[1:5]
    if variant not in ('pretrained', 'update-4', 'task-only', 'curriculum-task-only',
                       'curriculum-direct-novelty', 'curriculum-staged-novelty', 'astra-low',
                       'astra-high', 'astra-ultra', 'qwen-original'):
        raise ValueError(f'Unknown benchmark variant {variant}')
    if rule not in ('top-two', 'scaffold-sample', 'pooled-top-32') or (
        variant in ('astra-low', 'astra-high', 'astra-ultra', 'qwen-original') and not trace_source
    ):
        raise ValueError('Unexpected nomination rule or missing saved proposal traces')
    base, inputs, adapter, output = map(Path, sys.argv[5:])
    plan = read(output / 'frozen_protocol.json')
    if generation_seed:
        plan['qwen']['evaluation_seed'] = int(generation_seed)
    template = inputs / '7RPZ_template_protein_only.cif'
    if sha256(template.read_bytes()).hexdigest() != plan['boltz_template_sha256']:
        raise ValueError('Boltz-2 template differs from the archived screen')
    if read(inputs / 'verifier.json')['cli_args'] != plan['boltz_settings']['args']:
        raise ValueError('Boltz-2 CLI arguments differ from the archived screen')
    if version('boltz') != plan['boltz_settings']['package']:
        raise ValueError('Boltz-2 version differs from the archived screen')
    if not torch.cuda.is_available() or torch.version.cuda != '13.0':
        raise RuntimeError('The validated CUDA 13 runtime is unavailable')
    started = monotonic()
    cutoff = plan['boltz_selection']['fast_cutoff_inclusive']
    count, depth = plan['rollouts_per_model'], plan['proposals_per_rollout']
    if trace_source:
        path = Path(trace_source)
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if variant == 'astra-low' and digest != ASTRA_TRACE_SHA256:
            raise ValueError('Astra Low docking traces differ from the verified archive')
        original = json.loads(raw)
        chains = original['chains']
        reference = original.get('reference', {}).get('score')
        provenance = dict(checkpoint=variant, trace_source=str(path), trace_sha256=digest,
                          generation_seed=None if variant.startswith('astra-') else plan['qwen']['evaluation_seed'])
        write(output / 'provenance.json', provenance)
        print('MATCHED CONFIG ' + json.dumps(provenance), flush=True)
        generation_seconds = 0.0
    else:
        chains, reference, provenance, generation_seconds = generate_chains(variant, plan, base, adapter, output, cutoff)
    if len(chains) != count or any(len(chain) != depth for chain in chains):
        raise RuntimeError('The original proposal budget was not filled')
    docking_scores = {}
    if rule == 'pooled-top-32':
        nominations, docking_scores = nominate_pooled(chains)
    elif rule == 'scaffold-sample':
        nominations = nominate_with_scaffold_sample(chains, cutoff)
    else:
        nominations = nominate(chains, cutoff)
    selected = pool({variant: nominations})
    controls = deepcopy(plan['controls'])
    if len(controls) != 6 or len(selected) > count * 2:
        raise RuntimeError('The Boltz-2 control or nomination count is invalid')
    configs, identifiers = {}, {}
    for index, (smiles, sources) in enumerate(selected.items(), 1):
        name = f'ligand_{index:03d}'
        config = deepcopy(controls['mrtx1133'])
        config['sequences'][1]['ligand']['smiles'] = smiles
        configs[name] = config
        identifiers[name] = dict(smiles=smiles, nominating_rollouts=sources)
        if docking_scores:
            identifiers[name]['docking_score'] = docking_scores[smiles]
    payload = dict(sorted({**controls, **configs}.items()))
    for config in payload.values():
        config['templates'] = [{**item, 'cif': str(template)} for item in config['templates']]
    write(output / 'nominations.json', dict(rollouts=nominations, candidates=identifiers))
    print(f'MATCHED PANEL {len(selected)} unique nominees + {len(controls)} controls ({rule})', flush=True)
    scored = predict(payload, output, plan['boltz_settings']['args'])
    probabilities = {name: result['affinity_probability_binary'] for name, result in scored.items()}
    if probabilities['mrtx1133'] < 0.5:
        raise ValueError('The Boltz-2 crystallographic control failed the archived threshold')
    by_smiles = {item['smiles']: probabilities[name] for name, item in identifiers.items()}
    metrics = measure(chains, nominations, by_smiles, cutoff)
    ranked = sorted(by_smiles.values(), reverse=True)
    hit_flags = [any(by_smiles[key] >= 0.5 for key in nominations.get(i, ())) for i in range(1, count+1)]
    report = dict(status='complete', metrics=metrics, ranked_binder_scores=ranked, provenance=provenance,
                  controls={name: probabilities[name] for name in controls}, unidock_reference=reference,
                  hit_searches=hit_flags, nomination_rule=rule,
                  generation_and_docking_seconds=generation_seconds, wall_seconds=monotonic() - started)
    if rule == 'scaffold-sample':
        report['nomination_seed'] = NOMINATION_SEED
        report['confirmation'] = confirm_best(payload, identifiers, probabilities, output, plan['boltz_settings']['args'])
        report['wall_seconds'] = monotonic() - started
    if rule == 'pooled-top-32':
        report.pop('hit_searches')
        metrics.pop('boltz_hit_rollouts')
        metrics.pop('nominated_rollouts')
        metrics['selected_at_or_below_minus_9'] = sum(score <= cutoff for score in docking_scores.values())
        metrics['best_selected_docking'] = min(docking_scores.values(), default=None)
        metrics['worst_selected_docking'] = max(docking_scores.values(), default=None)
    write(output / 'summary.json', report)
    print('MATCHED BENCHMARK ' + json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
PYTHON

exec "$calibrated/.venv/bin/python" -u "$output/benchmark.py" "$variant" "$nomination_rule" \
    "$trace_source" "$generation_seed" "$base" "$inputs" "$adapter" "$output"
