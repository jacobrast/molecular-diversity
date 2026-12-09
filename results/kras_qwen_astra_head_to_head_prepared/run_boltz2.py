import json
from pathlib import Path

import modal


base_image = (modal.Image.from_registry('dptechnology/unidock:1.2.0', add_python='3.11')
         .pip_install('numpy==1.26.4', 'scipy==1.11.4', 'rdkit==2026.3.3', 'vina==1.2.7',
                      'meeko==0.7.1', 'gemmi==0.7.5')
         .env({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
         .pip_install('torch==2.8.0', index_url='https://download.pytorch.org/whl/cu128')
         .pip_install('boltz==2.2.1'))
image = base_image.add_local_python_source('run_boltz2')
app = modal.App('boltz2-kras-pose-and-affinity')
args = ['--model', 'boltz2', '--accelerator', 'gpu', '--devices', '1', '--seed', '703',
        '--recycling_steps', '10', '--diffusion_samples', '5', '--diffusion_samples_affinity', '5',
        '--max_parallel_samples', '5', '--no_kernels', '--num_workers', '0', '--preprocessing-threads', '2']


@app.function(image=image, gpu='A100', cpu=6, memory=24576, timeout=1200, max_containers=1)
def predict(inputs, template):
    import subprocess
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix='boltz-kras-') as scratch:
        root = Path(scratch)
        folder = root / 'inputs'
        folder.mkdir()
        template_path = root / '7RPZ_template_protein_only.cif'
        template_path.write_text(template)
        for name, config in inputs.items():
            config = {**config, 'templates': [{**config['templates'][0], 'cif': str(template_path)}]}
            (folder / f'{name}.yaml').write_text(json.dumps(config, indent=2) + '\n')
        cmd = ['boltz', 'predict', str(folder), '--out_dir', str(root/'output'), '--cache', str(root/'cache'), *args]
        subprocess.run(cmd, cwd=root, check=True)
        results = root/'output'/'boltz_results_inputs'/'predictions'
        assert results.is_dir()
        for name in inputs:
            assert (results/name/f'affinity_{name}.json').is_file(), name
            assert len(list((results/name).glob('*_model_*.cif'))) == 5, name
        files = {str(path.relative_to(results)): path.read_bytes()
                 for path in results.rglob('*') if path.is_file()}
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
        return files, gpu


@app.local_entrypoint()
def main():
    af = Path('results/kras_gpt62_alphafold3_20261121')
    root = Path('results/kras_gpt62_boltz2_20261121')
    root.mkdir(exist_ok=True)
    inputs = {}
    for path in sorted((af/'inputs').glob('*.json')):
        data = json.loads(path.read_text())
        entities = data['sequences']
        protein = entities[0]['protein']
        assert [obj['ligand']['ccdCodes'] for obj in entities[2:]] == [['GDP'], ['MG']]
        key = data['name']
        inputs[key] = {'version': 1, 'sequences': [
            {'protein': {'id': 'A', 'sequence': protein['sequence'], 'msa': 'empty'}},
            entities[1], {'ligand': {'id': 'C', 'ccd': 'GDP'}}, {'ligand': {'id': 'D', 'ccd': 'MG'}},
        ], 'templates': [{'cif': '7RPZ_template_protein_only.cif', 'chain_id': 'A', 'template_id': 'A'}],
            'properties': [{'affinity': {'binder': 'B'}}]}
    assert len(inputs) == 2
    template = (af/'7RPZ_template_protein_only.cif').read_text()
    (root/'protocol.json').write_text(json.dumps({'boltz_version': '2.2.1', 'modal_app_id': app.app_id,
                                                 'cli_args': args, 'inputs': inputs}, indent=2) + '\n')
    files, gpu = predict.remote(inputs, template)
    for name, payload in files.items():
        path = root/'predictions'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    print(json.dumps({'gpu': gpu, 'output': str(root.resolve())}), flush=True)
