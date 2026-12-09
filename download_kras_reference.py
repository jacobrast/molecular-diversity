"""Download public ChEMBL and BindingDB structures by public KRAS target identifiers."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen


CHEMBL = 'https://www.ebi.ac.uk/chembl/api/data/'
BINDINGDB = 'https://bindingdb.org/rest/getLigandsByUniprots'
TARGET = 'CHEMBL2189121'
UNIPROT = 'P01116'
DEST = Path('results/kras_7rpz_unidock_detail_20261121_v1')


def get(url):
    for attempt in range(4):
        try:
            request = Request(url, headers={'User-Agent': 'public KRAS literature reference/1.0'})
            with urlopen(request, timeout=50) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
        sleep(1.5 * (2 ** attempt))


def chembl():
    query = {'target_chembl_id': TARGET, 'limit': 1000,
             'only': 'molecule_chembl_id,canonical_smiles,assay_chembl_id,document_chembl_id'}
    url = CHEMBL + 'activity.json?' + urlencode(query)
    records = {}
    activities = 0
    total = None
    while url:
        page = get(url)
        meta = page['page_meta']
        if total is None:
            total = meta['total_count']
        for row in page['activities']:
            smiles = row['canonical_smiles']
            if smiles:
                chembl_id = row['molecule_chembl_id']
                record = records.setdefault(chembl_id, {'smiles': smiles, 'documents': set(), 'assays': set()})
                if row['document_chembl_id']:
                    record['documents'].add(row['document_chembl_id'])
                if row['assay_chembl_id']:
                    record['assays'].add(row['assay_chembl_id'])
        activities += len(page['activities'])
        if activities == total or activities % 5000 == 0:
            print(f'ChEMBL activities {activities}/{total}', flush=True)
        url = urljoin(CHEMBL, meta['next']) if meta['next'] else None
    assert activities == total and len(records) >= 100
    return {'target': TARGET, 'activities': activities,
            'molecules': {k: {**v, 'documents': sorted(v['documents']), 'assays': sorted(v['assays'])}
                          for k, v in records.items()}}


def bindingdb():
    params = {'uniprot': UNIPROT, 'cutoff': '100000', 'response': 'application/json'}
    response = get(BINDINGDB + '?' + urlencode(params))
    payload = next(iter(response.values()))
    affinities = payload['affinities']
    records = {}
    for r in affinities:
        if r.get('smile') and r.get('monomerid'):
            key = str(r['monomerid'])
            record = records.setdefault(key, {'smiles': r['smile'], 'pmids': set(), 'dois': set()})
            for field in ('pmid', 'doi'):
                if value := r.get(field):
                    record[field + 's'].add(str(value))
    assert len(records) >= 100
    return {'target': UNIPROT, 'activities': len(affinities), 'cutoff_nm': 100000,
            'molecules': {k: {**v, 'pmids': sorted(v['pmids']), 'dois': sorted(v['dois'])}
                          for k, v in records.items()}}


def download(name, fetch):
    output = DEST / f'{name}_kras_activity_structures.json'
    if output.exists():
        return
    result = fetch()
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(output)
    print(f'{name} reference: {len(result["molecules"])} compounds', flush=True)


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(download, name, fn) for name, fn in [('chembl', chembl), ('bindingdb', bindingdb)]]
        for job in jobs:
            job.result()
