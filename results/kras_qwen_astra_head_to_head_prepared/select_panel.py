"""Apply the same bounded Boltz-2 selection rule to every rollout."""

from collections import defaultdict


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
