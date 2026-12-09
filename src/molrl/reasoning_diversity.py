"""Offline diversity of observable traces, independent of molecular correctness.

No model downloads or API calls. Embeddings must be supplied with provenance.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean
import argparse
import json
import math
import random
import re


def lexical_tokens(text):
    if text is None:
        return []
    return re.findall(r'\w+|[^\w\s]', text.casefold(), flags=re.UNICODE)


def chemistry_masked_text(text):
    """Mask explicit candidates and numbers while retaining strategy prose.

    This deterministic sensitivity view is not chemical NER. It replaces
    whitespace-delimited tokens containing SMILES control characters, compact
    element/formula patterns, and numeric literals; the output records that
    limitation explicitly.
    """
    if text is None:
        return ''
    text = re.sub(r'(?<!\w)[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?!\w)', '<NUM>', text)
    pattern = re.compile(
        r'(?<!\S)(?=\S*[\[\]()=#@/\\])\S+|(?<!\S)(?:[A-Z][a-z]?\d*){2,}(?!\S)'
    )
    return pattern.sub('<CHEM>', text)


def jaccard_distance(a, b):
    """Empty comparisons are unavailable, not maximally diverse."""
    a, b = set(a), set(b)
    if not a or not b:
        return None
    return 1 - len(a & b) / len(a | b)


def ngrams(tokens, n=3):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def cosine_distance(a, b):
    if len(a) != len(b) or not a:
        raise ValueError('Embedding dimensions must match and be nonempty')
    if not all(math.isfinite(x) for x in [*a, *b]):
        raise ValueError('Nonfinite embedding')
    na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        return None
    cosine = max(-1., min(1., sum(x*y for x,y in zip(a,b))/(na*nb)))
    return 1-cosine


def eligible(row):
    return row['reasoning_complete'] is True and bool(lexical_tokens(row['reasoning_text']))


def make_pairs(rows):
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        if row['id'] in ids:
            raise ValueError('Duplicate record id')
        ids.add(row['id'])
        if type(row['attempt']) is not int or not 1 <= row['attempt'] <= 20:
            raise ValueError('Attempt must be an integer in 1..20')
        groups[row['model'],row['task_id'],row['episode']].append(row)
    for group in groups.values():
        if len(group) != 20 or {r['attempt'] for r in group} != set(range(1,21)):
            raise ValueError('Require complete 20-attempt episodes, including failed answers')
    pairs = []
    for (model,task,episode),group in sorted(groups.items()):
        for a,b in combinations(sorted(group,key=lambda r:r['attempt']),2):
            pairs.append(('within_episode',model,task,str(episode),a,b))
    positions = defaultdict(list)
    for row in rows:
        positions[row['model'],row['task_id'],row['attempt']].append(row)
    for (model,task,position),group in sorted(positions.items()):
        for a,b in combinations(sorted(group,key=lambda r:str(r['episode'])),2):
            pairs.append(('matched_position',model,task,str(position),a,b))
    return pairs


def analyze(rows, embeddings=None, masked_embeddings=None):
    embeddings = embeddings or {}
    masked_embeddings = masked_embeddings or {}
    records = []
    for kind,model,task,unit,a,b in make_pairs(rows):
        good = eligible(a) and eligible(b)
        ta,tb = lexical_tokens(a['reasoning_text']),lexical_tokens(b['reasoning_text'])
        ma,mb = (lexical_tokens(chemistry_masked_text(a['reasoning_text'])),
                 lexical_tokens(chemistry_masked_text(b['reasoning_text'])))
        token_distance = None
        if good and a.get('tokenizer_id') and a.get('tokenizer_id') == b.get('tokenizer_id'):
            token_distance = jaccard_distance(a.get('reasoning_token_ids',[]),b.get('reasoning_token_ids',[]))
        semantic = None
        if good and a['id'] in embeddings and b['id'] in embeddings:
            semantic = cosine_distance(embeddings[a['id']],embeddings[b['id']])
        masked_semantic = None
        if good and a['id'] in masked_embeddings and b['id'] in masked_embeddings:
            masked_semantic = cosine_distance(masked_embeddings[a['id']],masked_embeddings[b['id']])
        pair_id=sha256(json.dumps([kind,a['id'],b['id']]).encode()).hexdigest()[:24]
        records.append(dict(pair_id=pair_id,kind=kind,model=model,task_id=task,unit=unit,
                            a_id=a['id'],b_id=b['id'],eligible=good,
                            word_jaccard_distance=jaccard_distance(ta,tb) if good else None,
                            trigram_jaccard_distance=jaccard_distance(ngrams(ta),ngrams(tb)) if good else None,
                            chemistry_masked_word_jaccard_distance=jaccard_distance(ma,mb) if good else None,
                            chemistry_masked_trigram_jaccard_distance=jaccard_distance(ngrams(ma),ngrams(mb)) if good else None,
                            shared_tokenizer_jaccard_distance=token_distance,
                            embedding_cosine_distance=semantic,
                            chemistry_masked_embedding_cosine_distance=masked_semantic,
                            validity_stratum=_pair_stratum(a,b,'valid'),
                            qualification_stratum=_pair_stratum(a,b,'constraints_satisfied')))
    groups=defaultdict(list)
    for pair in records:
        groups[pair['model'],pair['task_id'],pair['kind']].append(pair)
    summaries=[]
    metric_names=['word_jaccard_distance','trigram_jaccard_distance',
                  'chemistry_masked_word_jaccard_distance','chemistry_masked_trigram_jaccard_distance',
                  'shared_tokenizer_jaccard_distance','embedding_cosine_distance',
                  'chemistry_masked_embedding_cosine_distance']
    for (model,task,kind),pairs in sorted(groups.items()):
        metrics={}
        for metric in metric_names:
            units=defaultdict(list)
            for pair in pairs:
                if pair[metric] is not None:units[pair['unit']].append(pair[metric])
            metrics[metric]=dict(eligible_pairs=sum(map(len,units.values())),
                                 units_with_metric=len(units),
                                 mean_of_unit_means=mean(mean(v) for v in units.values()) if units else None)
        summaries.append(dict(model=model,task_id=task,kind=kind,potential_pairs=len(pairs),
                              eligible_trace_pairs=sum(p['eligible'] for p in pairs),metrics=metrics))
    coverage=[]
    for (model,task),group in sorted(_group_rows(rows).items()):
        lengths=[len(lexical_tokens(r['reasoning_text'])) for r in group if eligible(r)]
        coverage.append(dict(model=model,task_id=task,attempts=len(group),
                             complete_nonempty_traces=len(lengths),
                             unavailable_or_incomplete=len(group)-len(lengths),
                             mean_lexical_tokens=mean(lengths) if lengths else None,
                             min_lexical_tokens=min(lengths) if lengths else None,
                             median_lexical_tokens=_quantile(lengths,.5),
                             p90_lexical_tokens=_quantile(lengths,.9),
                             max_lexical_tokens=max(lengths) if lengths else None,
                             reasoning_token_count_distribution=_distribution(
                                 [r['reasoning_token_count'] for r in group
                                  if eligible(r) and type(r.get('reasoning_token_count')) is int]
                             )))
    strata=[]
    for field in ['validity_stratum','qualification_stratum']:
        grouped=defaultdict(list)
        for pair in records:
            if pair['eligible'] and pair[field] is not None:
                grouped[pair['model'],pair['task_id'],pair['kind'],pair[field]].append(pair)
        for (model,task,kind,stratum),pairs in sorted(grouped.items()):
            strata.append(dict(model=model,task_id=task,kind=kind,stratification=field,
                               stratum=stratum,eligible_pairs=len(pairs),metrics={metric:mean(
                                   p[metric] for p in pairs if p[metric] is not None
                               ) if any(p[metric] is not None for p in pairs) else None for metric in metric_names}))
    associations=_episode_associations(rows,records)
    return dict(summary=summaries,trace_coverage=coverage,pairs=records,
                stratified_pair_metrics=strata,episode_diversity_molecule_coverage=associations,
                chemistry_masking={
                    'purpose':'Sensitivity analysis removing explicit candidate/formula strings and numeric literals; not chemical NER.',
                    'replacement_tokens':['<CHEM>','<NUM>'],
                },
                interpretation='Diversity of observable complete trace text, not verified internal reasoning. '
                'Distances are macro-averaged over episode or attempt-position units; pairs are correlated. '
                'Within-episode histories differ. Matched positions across episodes need not have identical histories.')


def _group_rows(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['model'],r['task_id']].append(r)
    return groups


def _pair_stratum(a,b,field):
    if field not in a or field not in b:return None
    values=bool(a[field]),bool(b[field])
    return 'both' if all(values) else 'neither' if not any(values) else 'mixed'


def _quantile(values,q):
    if not values:return None
    ordered=sorted(values);position=(len(ordered)-1)*q;low=int(position);high=min(low+1,len(ordered)-1)
    return ordered[low]+(ordered[high]-ordered[low])*(position-low)


def _distribution(values):
    return dict(count=len(values),minimum=min(values) if values else None,median=_quantile(values,.5),
                p90=_quantile(values,.9),maximum=max(values) if values else None,
                mean=mean(values) if values else None)


def _ranks(values):
    order=sorted(range(len(values)),key=values.__getitem__);ranks=[0.]*len(values);i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        rank=(i+j-1)/2+1
        for index in order[i:j]:ranks[index]=rank
        i=j
    return ranks


def _spearman(xs,ys):
    if len(xs)<3:return None
    rx,ry=_ranks(xs),_ranks(ys);mx,my=mean(rx),mean(ry)
    numerator=sum((x-mx)*(y-my) for x,y in zip(rx,ry))
    dx=sum((x-mx)**2 for x in rx);dy=sum((y-my)**2 for y in ry)
    return numerator/math.sqrt(dx*dy) if dx and dy else None


def _episode_associations(rows,pairs):
    grouped_rows=defaultdict(list);grouped_pairs=defaultdict(list)
    for row in rows:grouped_rows[row['model'],row['task_id'],str(row['episode'])].append(row)
    for pair in pairs:
        if pair['kind']=='within_episode' and pair['eligible']:
            grouped_pairs[pair['model'],pair['task_id'],pair['unit']].append(pair)
    episodes=[]
    for key,group in sorted(grouped_rows.items()):
        pair_group=grouped_pairs[key]
        qualifying={r.get('canonical_smiles') for r in group
                    if r.get('valid') and r.get('constraints_satisfied') and r.get('canonical_smiles')}
        episodes.append(dict(model=key[0],task_id=key[1],episode=key[2],
                             distinct_qualifying_canonical_molecules=len(qualifying),
                             eligible_reasoning_pairs=len(pair_group),
                             word_jaccard_distance=mean(p['word_jaccard_distance'] for p in pair_group)
                             if pair_group else None,
                             trigram_jaccard_distance=mean(p['trigram_jaccard_distance'] for p in pair_group)
                             if pair_group else None))
    correlations=[]
    by_model=defaultdict(list)
    for row in episodes:
        if row['word_jaccard_distance'] is not None:by_model[row['model']].append(row)
    for model,group in sorted(by_model.items()):
        coverage=[r['distinct_qualifying_canonical_molecules'] for r in group]
        correlations.append(dict(model=model,episodes=len(group),
                                 spearman_word_distance_vs_molecular_coverage=_spearman(
                                     [r['word_jaccard_distance'] for r in group],coverage),
                                 spearman_trigram_distance_vs_molecular_coverage=_spearman(
                                     [r['trigram_jaccard_distance'] for r in group],coverage),
                                 interpretation='Descriptive episode-level association; pairs and episodes are correlated.'))
    return dict(episodes=episodes,correlations=correlations)


def judge_summary(payload, pairs):
    """Ingest external blinded judgments.

    A single presented order per pair is sufficient for an exhaustive one-call
    analysis.  When both orders are present, retain the original order-balanced
    estimates and disagreement diagnostics as a separate, stricter view.
    """
    metadata=payload['metadata']
    if not all(metadata.get(k) for k in ['model','revision','prompt_sha256']):
        raise ValueError('Judge model, revision and rubric hash required')
    lookup={p['pair_id']:p for p in pairs};grouped=defaultdict(dict)
    for j in payload['judgments']:
        if j['pair_id'] not in lookup or not lookup[j['pair_id']]['eligible']:
            raise ValueError('Unknown or ineligible judged pair')
        if type(j['reversed']) is not bool or type(j['insufficient']) is not bool:
            raise ValueError('Judgment flags must be booleans')
        key=j['reversed'];group=grouped[j['pair_id']]
        if key in group:raise ValueError('Duplicate pair/order judgment')
        for metric in ['strategy_similarity','constraint_check_similarity']:
            value=j[metric]
            if j['insufficient']:
                if value is not None:raise ValueError('Insufficient judgment must have null scores')
            elif type(value) is not int or not 0<=value<=4:
                raise ValueError('Judge scores must be integers in 0..4')
        group[key]=j
    groups=defaultdict(list)
    for pair_id,orders in grouped.items():
        pair=lookup[pair_id]
        groups[pair['model'],pair['task_id'],pair['kind']].append(orders)
    summaries=[]
    for (model,task,kind),orders_list in sorted(groups.items()):
        sufficient=[j for orders in orders_list for j in orders.values()
                    if not j['insufficient']]
        balanced=[orders for orders in orders_list if set(orders)=={False,True}
                  and not any(j['insufficient'] for j in orders.values())]
        metrics={}
        for metric in ['strategy_similarity','constraint_check_similarity']:
            all_scores=[j[metric] for j in sufficient]
            scores=[mean(j[metric] for j in orders.values()) for orders in balanced]
            gaps=[abs(orders[False][metric]-orders[True][metric]) for orders in balanced]
            metrics[metric]=dict(mean_similarity_all_sufficient_judgments=(
                                     mean(all_scores) if all_scores else None),
                                 mean_similarity=mean(scores) if scores else None,
                                 mean_absolute_order_gap=mean(gaps) if gaps else None,
                                 pairs_with_order_disagreement=sum(g>0 for g in gaps))
        summaries.append(dict(model=model,task_id=task,kind=kind,
                              judged_pairs=len(orders_list),
                              judgment_calls=sum(len(orders) for orders in orders_list),
                              sufficient_judgments=len(sufficient),
                              balanced_sufficient_pairs=len(balanced),
                              unpaired_or_insufficient_pairs=len(orders_list)-len(balanced),metrics=metrics))
    return dict(provenance=metadata,summary=summaries,
                interpretation='Ordinal similarity judgments; descriptive means only. '
                'The all-sufficient mean supports one judgment per pair. The stricter balanced mean '
                'requires both presentation orders; unpaired/insufficient denominators are retained.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempts',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--embeddings',type=Path,help='JSON: metadata{model,revision,preprocessing}, vectors{id:[floats]}')
    p.add_argument('--masked-embeddings',type=Path,help='Same schema after the declared chemistry masking transform')
    p.add_argument('--judgments',type=Path,help='External JSON: metadata{model,revision,prompt_sha256}, judgments[]')
    p.add_argument('--judge-pairs-per-task-kind',type=int,default=0)
    p.add_argument('--seed',type=int,default=8077100)
    args=p.parse_args()
    if args.judge_pairs_per_task_kind < 0:raise ValueError('Judge count must be nonnegative')
    rows=[json.loads(line) for line in args.attempts.read_text().splitlines() if line.strip()]
    embeddings={};metadata=None;masked_embeddings={};masked_metadata=None
    if args.embeddings:
        payload=json.loads(args.embeddings.read_text());metadata=payload['metadata']
        if not all(metadata.get(k) for k in ['model','revision','preprocessing']):
            raise ValueError('Embedding model, revision and preprocessing provenance required')
        embeddings=payload['vectors']
    if args.masked_embeddings:
        payload=json.loads(args.masked_embeddings.read_text());masked_metadata=payload['metadata']
        if not all(masked_metadata.get(k) for k in ['model','revision','preprocessing']):
            raise ValueError('Masked embedding model, revision and preprocessing provenance required')
        masked_embeddings=payload['vectors']
    result=analyze(rows,embeddings,masked_embeddings)
    result['input_sha256']=sha256(args.attempts.read_bytes()).hexdigest()
    result['embedding_provenance']=metadata
    result['chemistry_masked_embedding_provenance']=masked_metadata
    args.output.mkdir(parents=True,exist_ok=True)
    pairs=result.pop('pairs')
    if args.judgments:
        result['judge_similarity']=judge_summary(json.loads(args.judgments.read_text()),pairs)
        result['judgments_sha256']=sha256(args.judgments.read_bytes()).hexdigest()
    (args.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.output/'pairs.jsonl').write_text(''.join(json.dumps(p,allow_nan=False)+'\n' for p in pairs))
    pool=defaultdict(list)
    for pair in pairs:
        if pair['eligible']:pool[pair['model'],pair['task_id'],pair['kind']].append(pair)
    rng=random.Random(args.seed);lookup={r['id']:r for r in rows};judges=[]
    for key,group in sorted(pool.items()):
        for pair in rng.sample(group,min(args.judge_pairs_per_task_kind,len(group))):
            for reverse in [False,True]:
                a,b=(pair['b_id'],pair['a_id']) if reverse else (pair['a_id'],pair['b_id'])
                judges.append(dict(pair_id=pair['pair_id'],reversed=reverse,
                                   trace_a=lookup[a]['reasoning_text'],trace_b=lookup[b]['reasoning_text']))
    (args.output/'judge_inputs.jsonl').write_text(''.join(json.dumps(j)+'\n' for j in judges))
    print(json.dumps({'attempts':len(rows),'pairs':len(pairs),'judge_inputs_exported':len(judges),
                      'judge_api_calls':0,'embeddings_supplied':bool(embeddings)}))


if __name__=='__main__':main()
