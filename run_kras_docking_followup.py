"""GPT-6.2 Sol rollout and detailed redocking against the frozen 7RPZ benchmark."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import dist, isfinite
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import Request, urlopen

import modal


app = modal.App('kras-7rpz-docking-followup')
BASE_IMAGE = (modal.Image.from_registry('dptechnology/unidock:1.2.0', add_python='3.11')
              .pip_install('numpy==1.26.4', 'scipy==1.11.4', 'rdkit==2026.3.3', 'vina==1.2.7',
                           'meeko==0.7.1', 'gemmi==0.7.5')
              .env({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}))
image = BASE_IMAGE.add_local_python_source('run_kras_docking_followup')
BASE = Path('results/kras_qwen4b_long_rollout_20261121_v3')
DIVERSITY = Path('results/kras_qwen4b_diversity_long_rollout_20261121_v1')
OUTPUT = Path('results/kras_gpt62_sol_long_rollout_20261121_v2')
MODEL = 'gpt-6.2-sol'
DETAIL_SEEDS = (703, 1703, 2703)
TOP_RULE = 'Every distinct Fast score <= -9, with at least the ten strongest compounds per model'


def xyz(line):
    return tuple(float(line[i:i+8]) for i in (30, 38, 46))


def prepare_ligand(canonical):
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(canonical))
    params = AllChem.ETKDGv3()
    params.randomSeed = int.from_bytes(sha256(canonical.encode()).digest()[:4], 'little') % (2**31 - 1)
    params.numThreads = 1
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise ValueError('ETKDG embedding failed')
    if not AllChem.MMFFHasAllMoleculeParams(mol) or AllChem.MMFFOptimizeMolecule(mol, maxIters=200) < 0:
        raise ValueError('MMFF unavailable or failed')
    setup, = MoleculePreparation().prepare(mol)
    pdbqt, ok, error = PDBQTWriterLegacy.write_string(setup)
    if not ok:
        raise ValueError(error)
    return pdbqt


def feedback(row):
    candidate = row.get('canonical') or row['raw'].replace('\n', ' ').strip()[:110] or '(empty)'
    if row.get('score') is not None:
        result = f"score {row['score']:.2f}; Asp12 distance {row['asp12_min_A']:.1f} A"
    else:
        result = row.get('error') or 'no score'
    if row.get('repeat'):
        result += '; repeated'
    return f'{candidate} | {result}\n'


def classify(raw, native_graph):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    raw = raw.strip()
    block = re.fullmatch(r'```(?:smiles)?\s*([^\s`]+)\s*```', raw, re.IGNORECASE)
    if block:
        raw = block.group(1)
    mol = Chem.MolFromSmiles(raw) if raw and not any(c.isspace() for c in raw) else None
    if mol is None:
        return {'error': 'invalid SMILES'}
    row = {'canonical': Chem.MolToSmiles(mol),
           'scaffold': MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)}
    elements = {6, 7, 8, 9, 15, 16, 17, 35, 53}
    if (len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0 or
            any(atom.GetAtomicNum() not in elements for atom in mol.GetAtoms())):
        row['error'] = 'outside neutral organic domain'
    elif not 250 <= Descriptors.MolWt(mol) <= 600 or rdMolDescriptors.CalcNumRotatableBonds(mol) > 10:
        row['error'] = 'outside size or flexibility limits'
    elif Chem.MolToSmiles(mol, isomericSmiles=False) == native_graph:
        row['error'] = 'excluded crystal reference'
    return row


class DockingEngine:
    def initialize(self):
        from rdkit import Chem, rdBase

        rdBase.DisableLog('rdApp.error')
        self.scratch = TemporaryDirectory(prefix='kras-dock-')
        self.root = Path(self.scratch.name)
        self.unidock = shutil.which('unidock')
        if not self.unidock:
            raise RuntimeError('Uni-Dock executable missing')
        def fetch(url):
            request = Request(url, headers={'User-Agent': 'public-7rpz-followup/1.0'})
            with urlopen(request, timeout=30) as response:
                return response.read()

        pdb = fetch('https://files.rcsb.org/download/7RPZ.pdb')
        expected = '6dae3273f94ab03890b77a28c5440416da6df9065eae8e69cb19b35a17333dff'
        if sha256(pdb).hexdigest() != expected:
            raise ValueError('7RPZ source hash differs from the frozen benchmark')
        sdf = fetch('https://models.rcsb.org/v1/7rpz/ligand?label_asym_id=C&label_comp_id=6IC&encoding=sdf')
        crystal = Chem.MolFromMolBlock(sdf.decode().split('$$$$', 1)[0], removeHs=True)
        if crystal is None or crystal.GetNumHeavyAtoms() != 44:
            raise ValueError('Unexpected identity for the crystallographic ligand')
        self.native = Chem.MolToSmiles(crystal)
        self.native_graph = Chem.MolToSmiles(crystal, isomericSmiles=False)
        protein = [line[:16] + ' ' + line[17:] for line in pdb.decode().splitlines()
                   if line.startswith('ATOM  ') and line[21] == 'A' and line[16] in ' A']
        assert len(protein) >= 1000
        (self.root / 'protein.pdb').write_text('\n'.join(protein) + '\nEND\n')
        self.receptor = self.root / 'protein.pdbqt'
        proc = subprocess.run(['mk_prepare_receptor.py', '--read_pdb', str(self.root / 'protein.pdb'),
                               '-p', str(self.receptor), '-a'], capture_output=True, text=True, cwd=self.root)
        if proc.returncode or not self.receptor.is_file():
            raise RuntimeError(proc.stderr[-3000:])
        self.asp12 = [xyz(line) for line in protein if line[22:26].strip() == '12'
                      and line[12:16].strip() in ('OD1', 'OD2')]
        assert len(self.asp12) == 2

    def dock(self, ligands, mode, seed, keep_poses):
        with TemporaryDirectory(dir=self.root) as work:
            batch = Path(work)
            output = batch / 'out'
            output.mkdir()
            paths = []
            for index, (_, pdbqt) in enumerate(ligands):
                path = batch / f'candidate-{index:02}.pdbqt'
                path.write_text(pdbqt)
                paths.append(str(path))
            command = [self.unidock, '--receptor', str(self.receptor), '--gpu_batch', *paths,
                       '--dir', str(output), '--scoring', 'vina', '--search_mode', mode,
                       '--seed', str(seed), '--num_modes', '5', '--cpu', '4', '--verbosity', '0']
            for axis, center in zip('xyz', (1.052, 6.44, -24.162), strict=True):
                command += [f'--center_{axis}', str(center), f'--size_{axis}', '20']
            proc = subprocess.run(command, capture_output=True, text=True, timeout=180)
            if proc.returncode:
                raise RuntimeError(f'Uni-Dock failed {proc.returncode}: {proc.stdout[-1200:]} {proc.stderr[-1200:]}')
            results = {}
            for index, (canonical, _) in enumerate(ligands):
                path = output / f'candidate-{index:02}_out.pdbqt'
                if not path.is_file():
                    results[canonical] = {'error': 'missing Uni-Dock pose'}
                    continue
                pdbqt = path.read_text()
                pose = pdbqt.split('ENDMDL', 1)[0]
                score = re.search(r'REMARK VINA RESULT:\s+(-?\d+(?:\.\d+)?)', pose)
                atoms = [xyz(line) for line in pose.splitlines() if line.startswith(('ATOM', 'HETATM'))
                         and line[77:].strip() not in {'H', 'HD', 'HS'}]
                if not score or not atoms or not isfinite(float(score[1])):
                    results[canonical] = {'error': 'unparseable top pose'}
                    continue
                result = {'score': float(score[1]),
                          'asp12_min_A': round(min(dist(a, b) for a in atoms for b in self.asp12), 2)}
                if keep_poses:
                    result['poses_pdbqt'] = pdbqt
                results[canonical] = result
            if not any('score' in value for value in results.values()):
                raise RuntimeError('Uni-Dock returned no usable scores for the entire batch')
            return results

    def reference(self):
        controls = self.dock([(self.native, prepare_ligand(self.native))], 'fast', 703, False)
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
        return {'canonical': self.native, 'connectivity': self.native_graph, 'gpu': gpu,
                **controls[self.native]}

    def score(self, canonicals, mode='fast', seeds=(703,)):
        def prepare(canonical):
            try:
                return canonical, prepare_ligand(canonical), None
            except (ValueError, RuntimeError) as error:
                return canonical, None, f'ligand prep: {error}'

        with ThreadPoolExecutor(max_workers=4) as pool:
            prepared = list(pool.map(prepare, canonicals))
        results = {canonical: {'error': error} if error else {'runs': []}
                   for canonical, _, error in prepared}
        valid = [(canonical, pdbqt) for canonical, pdbqt, error in prepared if not error]
        for offset in range(0, len(valid), 32):
            batch = valid[offset:offset+32]
            for seed in seeds:
                for canonical, result in self.dock(batch, mode, seed, mode == 'detail').items():
                    results[canonical]['runs'].append({'seed': seed, **result})
        return results

    def public_controls(self, chembl_ids):
        from rdkit import Chem

        url = ('https://www.ebi.ac.uk/chembl/api/data/molecule.json?limit=100&molecule_chembl_id__in='
               + ','.join(chembl_ids))
        with urlopen(Request(url, headers={'User-Agent': 'public-7rpz-followup/1.0'}), timeout=45) as response:
            molecules = json.load(response)['molecules']
        canonicals = {mol['molecule_chembl_id']: Chem.MolToSmiles(Chem.MolFromSmiles(
            mol['molecule_structures']['canonical_smiles'])) for mol in molecules}
        assert canonicals.keys() == set(chembl_ids)
        return canonicals


@app.cls(image=image, gpu='A10', cpu=(4, 4), memory=(8192, 8192), timeout=900,
         max_containers=1, scaledown_window=100)
class Docking:
    @modal.enter()
    def initialize(self):
        self.engine = DockingEngine()
        self.engine.initialize()

    @modal.method()
    def reference(self):
        return self.engine.reference()

    @modal.method()
    def score(self, canonicals, mode='fast', seeds=(703,)):
        return self.engine.score(canonicals, mode, seeds)

    @modal.method()
    def public_controls(self, chembl_ids):
        return self.engine.public_controls(chembl_ids)


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def rollout_summary(chains, settings):
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location('frozen_kras_qwen', BASE / 'frozen_benchmark.py')
    frozen = module_from_spec(spec)
    spec.loader.exec_module(frozen)
    return frozen.summarize(chains, settings)


def benchmark(docker):
    from rdkit import rdBase
    from run_sol_compact_comparison import request

    rdBase.DisableLog('rdApp.error')
    control = load(BASE / 'summary.json')
    settings = control['protocol']
    prompt = control['prompt']
    protocol = {'model': MODEL, 'reasoning_effort': 'low', 'backend': 'authenticated Codex CLI',
                'sampling_controls': None, 'resolved_snapshot': None, 'parallel_requests': 16,
                'timeout_seconds': 75, 'transport_retries': 2, 'modal_app_id': app.app_id,
                'qwen_settings': settings, 'prompt': prompt}
    OUTPUT.mkdir(exist_ok=True)
    ledger = OUTPUT / 'rounds.jsonl'
    if (OUTPUT / 'summary.json').is_file():
        raise RuntimeError('Benchmark already completed')
    if (OUTPUT / 'protocol.json').is_file():
        existing = load(OUTPUT / 'protocol.json')
        assert {k: v for k, v in existing.items() if k != 'modal_app_id'} == {
            k: v for k, v in protocol.items() if k != 'modal_app_id'}
        assert (OUTPUT / 'frozen_benchmark.py').read_bytes() == Path(__file__).read_bytes()
    else:
        shutil.copyfile(__file__, OUTPUT / 'frozen_benchmark.py')
        write(OUTPUT / 'protocol.json', protocol)

    chains = [[] for _ in range(settings['rollouts'])]
    cache = {}
    timings = []
    if ledger.exists():
        for step, line in enumerate(ledger.read_text().splitlines(), 1):
            saved = json.loads(line)
            timings.append(saved['timing'])
            for idx, (chain, row) in enumerate(zip(chains, saved['rows'], strict=True)):
                assert row['step'] == step and row['rollout'] == idx
                chain.append(row)
                if row.get('canonical') and (row.get('score') is not None or
                                             row.get('error', '').startswith('ligand prep:')):
                    cache[row['canonical']] = {key: row[key] for key in ('score', 'asp12_min_A', 'error') if key in row}

    def generate(prompt, wd):
        for retry in range(protocol['transport_retries'] + 1):
            response = request(prompt, protocol, wd)
            if not response['generation_error']:
                return {'raw': response['raw_output'], 'usage': response['usage'], 'transport_retries': retry}
        return {'raw': '', 'usage': {}, 'transport_retries': retry,
                'generation_error': response['generation_error'],
                'transport_stderr': response.get('stderr', '')[-600:]}

    started = monotonic()
    reference = docker.reference.remote()
    assert reference['canonical'] == control['reference']['canonical']
    print(json.dumps({'event': 'ready', 'reference': reference, 'starting_step': len(timings) + 1}), flush=True)
    with TemporaryDirectory(prefix='kras-gpt62-empty-') as cwd, ThreadPoolExecutor(
            max_workers=protocol['parallel_requests']) as executor, ledger.open('a') as handle:
        for step in range(len(timings) + 1, settings['depth'] + 1):
            start = monotonic()
            prompts = [prompt + ''.join(feedback(row) for row in chain) for chain in chains]
            generations = list(executor.map(lambda p: generate(p, cwd), prompts))
            generation_seconds = monotonic() - start
            if sum('generation_error' in item for item in generations) >= 4:
                raise RuntimeError(f'GPT transport failures at step {step}; completed rounds preserved: '
                                   + str(next(item for item in generations if 'generation_error' in item)))

            rows = []
            novel = {}
            for idx, (chain, result) in enumerate(zip(chains, generations, strict=True)):
                row = {'step': step, 'rollout': idx, 'score': None, **result}
                if 'generation_error' in result:
                    row['error'] = 'generation transport failure'
                else:
                    row.update(classify(row['raw'], reference['connectivity']))
                if canonical := row.get('canonical'):
                    row['repeat'] = any(past.get('canonical') == canonical for past in chain)
                    if 'error' not in row and canonical not in cache:
                        novel.setdefault(canonical, None)
                rows.append(row)

            start = monotonic()
            if novel:
                scores = docker.score.remote(list(novel))
                for canonical, result in scores.items():
                    cache[canonical] = (result['runs'][0] if 'runs' in result else result)
            docking_seconds = monotonic() - start
            for chain, row in zip(chains, rows, strict=True):
                if 'error' not in row:
                    row.update({key: value for key, value in cache[row['canonical']].items() if key != 'seed'})
                chain.append(row)
            timing = {'step': step, 'generation_seconds': generation_seconds,
                      'scoring_rpc_seconds': docking_seconds, 'new_docking': len(novel)}
            timings.append(timing)
            handle.write(json.dumps({'timing': timing, 'rows': rows}, allow_nan=False) + '\n')
            handle.flush()
            if step in settings['prefixes'] or step % 4 == 0:
                hit = sum(any(row['score'] is not None and row['score'] <= -10 for row in chain) for chain in chains)
                scored = sum(row['score'] is not None for chain in chains for row in chain)
                print(json.dumps({'event': 'progress', 'step': step, 'scored': scored,
                                  'hit_minus_10': hit, 'elapsed': round(monotonic() - started, 2)}), flush=True)

    with (OUTPUT / 'traces.jsonl').open('w') as handle:
        for chain in chains:
            handle.writelines(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in chain)
    result = {'protocol': protocol, 'prompt': prompt, 'reference': reference, 'timings': timings,
              'elapsed_seconds_this_invocation': monotonic() - started, 'summary': rollout_summary(chains, settings)}
    write(OUTPUT / 'summary.json', result)
    print(json.dumps(result['summary']['64'], indent=2), flush=True)


def candidate_panel(paths):
    chosen = {}
    for label, path in paths:
        unique = {}
        for line in (path / 'traces.jsonl').open():
            row = json.loads(line)
            if row.get('score') is not None:
                unique[row['canonical']] = row
        rankings = sorted(unique.values(), key=lambda row: (row['score'], row['canonical']))
        assert len(rankings) >= 10
        for rank, row in enumerate(rankings, 1):
            if rank > 10 and row['score'] > -9:
                break
            candidate = chosen.setdefault(row['canonical'], {'sources': {}, 'scaffold': row['scaffold']})
            candidate['sources'][label] = {'fast_score': row['score'], 'rank': rank}
    return chosen


def redock(docker, include_gpt):
    models = [('qwen_pretrained', BASE), ('qwen_diversity', DIVERSITY)]
    if include_gpt:
        models += [('gpt_6_2_sol', OUTPUT)]
    panel = candidate_panel(models)
    dest = Path('results/kras_7rpz_unidock_detail_20261121_v1')
    dest.mkdir(exist_ok=True)
    name = 'combined' if include_gpt else 'qwen'
    outfile = dest / f'{name}.json'
    if outfile.exists():
        raise RuntimeError(f'Already completed {outfile}')
    reference = docker.reference.remote()
    reference_canonical = reference['canonical']
    print(json.dumps({'event': 'redock_start', 'n_candidates': len(panel), 'scope': name,
                      'mode': 'detail', 'seeds': DETAIL_SEEDS, 'gpu': reference['gpu']}), flush=True)
    control_rows = load(Path('results/kras_7rpz_control_panel_20261121.json'))['rows']
    controls = docker.public_controls.remote([row['id'] for row in control_rows])
    existing = {}
    if include_gpt and (dest / 'qwen.json').is_file():
        old = load(dest / 'qwen.json')
        existing = old['candidates'] | old['controls'] | {reference_canonical: old['reference_detail']}
    all_molecules = set(panel) | {reference_canonical} | set(controls.values())
    to_score = sorted(all_molecules - existing.keys())
    scored = dict(existing)
    for offset in range(0, len(to_score), 32):
        scores = docker.score.remote(to_score[offset:offset+32], 'detail', DETAIL_SEEDS)
        for canonical, result in scores.items():
            tag = sha256(canonical.encode()).hexdigest()[:16]
            for run in result.get('runs', []):
                poses = run.pop('poses_pdbqt', None)
                if poses:
                    path = dest / 'poses' / f'{tag}-{run["seed"]}.pdbqt'
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(poses)
                    run['poses_file'] = str(path.relative_to(dest))
            values = [run['score'] for run in result.get('runs', []) if 'score' in run]
            result.update(best=min(values, default=None), median=median(values) if values else None,
                          worst=max(values, default=None), exact_seeds=len(values))
            scored[canonical] = result
        print(json.dumps({'event': 'redock_progress', 'scored': len(scored), 'total': len(all_molecules)}), flush=True)
    output = {'modal_app_id': app.app_id, 'gpu': reference['gpu'], 'selection': TOP_RULE, 'mode': 'detail',
              'seeds': DETAIL_SEEDS, 'ref_receptor': '7RPZ chain A protein atoms only',
              'reference_fast': reference, 'reference_detail': scored[reference_canonical],
              'candidates': {key: {**scored[key], **data} for key, data in panel.items()},
              'controls': {canonical: {**scored[canonical], 'chembl_id': chembl_id}
                           for chembl_id, canonical in controls.items()}}
    write(outfile, output)
    print(outfile.resolve(), flush=True)


@app.local_entrypoint()
def main(action: str = 'benchmark'):
    docker = Docking()
    if action == 'benchmark':
        benchmark(docker)
    elif action in {'redock-qwen', 'redock-all'}:
        redock(docker, include_gpt=action == 'redock-all')
    else:
        raise ValueError(action)
