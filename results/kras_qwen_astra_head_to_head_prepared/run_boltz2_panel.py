"""Time matched Boltz‑2 inference on 19 KRAS docking winners and a positive control."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import modal

from run_boltz2 import args as boltz_args, base_image


CACHE = '/opt/boltz2-cache'
image = (base_image.run_commands(
    'mkdir -p /opt/boltz2-cache',
    'python -u -c "from pathlib import Path; from boltz.main import download_boltz2; download_boltz2(Path(\'/opt/boltz2-cache\'))"',
).add_local_python_source('run_boltz2_panel', 'run_boltz2'))
app = modal.App('kras-boltz2-19-candidate-benchmark')
OUT = Path('results/kras_boltz2_19_panel_20261121_v1')
PRIOR = Path('results/kras_gpt62_boltz2_20261121')
DOCK = Path('results/kras_7rpz_unidock_detail_20261121_v1')
TEMPLATE = Path('results/kras_gpt62_alphafold3_20261121/7RPZ_template_protein_only.cif')
LEAD = 'kras_g12d_gpt_candidate'
CONTROL = 'kras_g12d_mrtx1133_control'


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


@app.function(image=image, gpu='A100', cpu=6, memory=24576, timeout=1500, max_containers=2)
def predict_shard(name, inputs, template):
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    import torch
    from boltz.main import predict as predict_cli
    from pytorch_lightning import Trainer

    def emit(**row):
        print(json.dumps({'shard': name, **row}, allow_nan=False), flush=True)

    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    stages = {}
    original = Trainer.predict

    def timed_predict(self, *args, **kwargs):
        phase = ('structure', 'affinity')[len(stages)]
        emit(event='start_pass', phase=phase, structures=len(inputs))
        torch.cuda.reset_peak_memory_stats()
        started = monotonic()
        value = original(self, *args, **kwargs)
        torch.cuda.synchronize()
        stages[phase] = {'seconds': monotonic() - started,
                         'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30}
        emit(event='finish_pass', phase=phase, **stages[phase])
        return value

    with TemporaryDirectory(prefix='boltz-kras-panel-') as directory:
        root = Path(directory)
        folder = root/'inputs'
        folder.mkdir()
        template_path = root/'7RPZ_template_protein_only.cif'
        template_path.write_text(template)
        for key, config in inputs.items():
            config = {**config, 'templates': [{**config['templates'][0], 'cif': str(template_path)}]}
            (folder/f'{key}.yaml').write_text(json.dumps(config))
        cmd = [str(folder), '--out_dir', str(root/'output'), '--cache', CACHE, *boltz_args]
        Trainer.predict = timed_predict
        started = monotonic()
        try:
            predict_cli.main(args=cmd, prog_name='boltz predict', standalone_mode=False)
        finally:
            Trainer.predict = original
        cli_seconds = monotonic() - started
        assert set(stages) == {'structure', 'affinity'}, stages
        output = root/'output'/'boltz_results_inputs'/'predictions'
        for key in inputs:
            assert (output/key/f'affinity_{key}.json').is_file(), key
            assert len(list((output/key).glob('*_model_*.cif'))) == 5, key
        bundle = Path(shutil.make_archive(str(root/'results'), 'zip', root_dir=output)).read_bytes()
        return {'bundle':bundle, 'timing':{'gpu':gpu, 'stages':stages, 'cli_seconds':cli_seconds,
                                            'complexes':len(inputs), 'torch_version':torch.__version__}}


def prepare():
    import copy

    docking = load(DOCK/'combined.json')
    identifiers = load(DOCK/'combined_prior_art.json')['candidates']
    reference = docking['reference_detail']['best']
    qualifying = [(s,r) for s,r in docking['candidates'].items() if r['exact_seeds'] == 3 and r['worst'] < reference]
    ranked = sorted(qualifying, key=lambda item: (item[1]['median'],item[0]))
    assert len(ranked) == 19 and reference == -13.277
    assert all(set(row['sources']) == {'gpt_6_2_sol'} for _,row in ranked)
    past = load(PRIOR/'protocol.json')
    assert past['cli_args'] == boltz_args and past['boltz_version'] == '2.2.1'
    lead = past['inputs'][LEAD]
    assert lead['sequences'][1]['ligand']['smiles'] == ranked[0][0]
    shards = [{}, {}]
    winners = {}
    for rank, (smiles, record) in enumerate(ranked, 1):
        key = LEAD if rank == 1 else f'kras_rank_{rank:02}'
        config = copy.deepcopy(lead)
        config['sequences'][1]['ligand']['smiles'] = smiles
        shard = (rank - 1) % 2
        shards[shard][key] = config
        winners[key] = {'unidock_rank':rank, 'inchikey':identifiers[smiles]['inchikey'], 'smiles':smiles,
                        'unidock_detail':record, 'shard':shard + 1}
    shards[1][CONTROL] = past['inputs'][CONTROL]
    assert [len(shard) for shard in shards] == [10,10]
    settings = {'boltz_version':'2.2.1', 'modal_app_id':app.app_id, 'cli_args':boltz_args,
                'template_sha256':sha256(TEMPLATE.read_bytes()).hexdigest(),
                'selection':'Three successful Detail seeds and the worst Vina score below the best MRTX1133 Detail score',
                'mrtx1133_best_detail':reference, 'binder_score_cutoffs':[0.5,0.9],
                'members':winners, 'control':CONTROL, 'shards':shards}
    return settings


@app.local_entrypoint()
def main():
    from io import BytesIO
    import shutil
    from zipfile import ZipFile

    settings = prepare()
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        previous = load(OUT/'protocol.json')
        assert {k:v for k,v in previous.items() if k!='modal_app_id'} == {k:v for k,v in settings.items() if k!='modal_app_id'}
    else:
        save(OUT/'protocol.json', settings)
        for name in ('run_boltz2_panel.py','run_boltz2.py'):
            shutil.copyfile(Path(__file__).with_name(name), OUT/name)
    template = TEMPLATE.read_text()
    print(json.dumps({'selected':len(settings['members']), 'shards':[len(s) for s in settings['shards']]}), flush=True)
    started = monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(predict_shard.remote, str(i), shard, template): i
                   for i, shard in enumerate(settings['shards'], 1)
                   if not (OUT/f'shard-{i}-timing.json').exists()}
        for future in as_completed(futures):
            index = futures[future]
            remote = future.result()
            with ZipFile(BytesIO(remote['bundle'])) as bundle:
                for file in bundle.infolist():
                    if file.is_dir():
                        continue
                    relative = Path(file.filename)
                    assert not relative.is_absolute() and '..' not in relative.parts
                    dest = OUT/'predictions'/relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(bundle.read(file))
            save(OUT/f'shard-{index}-timing.json', remote['timing'])
            print(json.dumps({'shard':index, 'returned_seconds':monotonic()-started, **remote['timing']}), flush=True)
    save(OUT/'dispatch.json', {'modal_app_id':app.app_id, 'seconds_this_invocation':monotonic()-started,
                               'new_shards':len(futures)})
