"""Exercise the running local API and worker; keep fixture jobs in a temporary Data root.

Usage: CMap/.venv/bin/python Capp/tests/job_pipeline_acceptance.py
The foreground production worker must have finished its acceptance run first.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image, TiffImagePlugin

CAPP = Path(__file__).resolve().parents[1]
ROOT = CAPP.parent


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base):
        self.base = base

    def request(self, path, *, token=None, method='GET', data=None, headers=None, expected=200):
        h = dict(headers or {})
        if token:
            h['Authorization'] = 'Bearer '+token
        req = Request(self.base+path, headers=h, data=data, method=method)
        try:
            res = urlopen(req,timeout=15)
        except HTTPError as exc:
            res = exc
        with res:
            payload = res.read()
            assert res.status == expected, (path,res.status,payload[:400])
            return json.loads(payload)

    def upload(self, zipped, trace=None, *, expected=202, **fields):
        boundary = uuid4().hex
        parts = []
        for k,v in fields.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        uploads = [('membrane', zipped)]
        if trace is not None:
            uploads.append(('tracing', trace))
        for k,b in uploads:
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{k}"\r\n\r\n'.encode()+b+b'\r\n')
        return self.request('/jobs',method='POST',data=b''.join(parts)+f'--{boundary}--\r\n'.encode(),
                            headers={'Content-Type':'multipart/form-data; boundary='+boundary},expected=expected)

    def wait(self, job, status):
        deadline=time.monotonic()+360
        while time.monotonic()<deadline:
            s=self.request(job['status_url'],token=job['job_token'])
            if s['status']==status:
                return s
            assert s['status'] not in ('failed','completed','cancelled'), s
            time.sleep(.1)
        raise TimeoutError(job['job_id'])

    def action(self, job, suffix, **options):
        return self.request(job['status_url']+suffix,token=job['job_token'],method='POST',**options)


def fixture(calibrations, numbers=None):
    result=io.BytesIO()
    with ZipFile(result,'w',ZIP_DEFLATED) as z:
        for idx,(x,y,dz) in enumerate(calibrations,1):
            f=io.BytesIO(); tags=TiffImagePlugin.ImageFileDirectory_v2()
            if x:
                tags[270]=f'ImageJ=1.53\nunit=micron\nspacing={dz}'
                tags[282]=x;tags[283]=y;tags[296]=1
            img=Image.new('L',(48,48))
            for k in range(48):
                img.putpixel((k,(k+idx)%48),200)
            img.save(f,format='TIFF',tiffinfo=tags)
            number=numbers[idx-1] if numbers else idx
            z.writestr(f'Example-T058-P{number:02d}.tif',f.getvalue())
    return result.getvalue()


def check_shapes(api, job, folder, *, test_retry=False):
    path = job['status_url'] + '/shape-descriptors'
    token = job['job_token']
    output = folder/'output/Morphology/shape_descriptors.csv'
    state = api.request(job['status_url'], token=token)
    assert state['shape_descriptors']['status'] == 'not_requested'
    assert not output.exists() and not (folder/'logs/shape_descriptors.log').exists()
    api.request(path, method='POST', expected=401)
    api.request(path, token='wrong-owner', method='POST', expected=404)
    api.request(job['status_url']+'/files/shape_descriptors', token=token, expected=404)

    def wait_for(expected):
        for _ in range(300):
            result = api.request(path, token=token)
            if result['status'] == expected:
                return result
            assert result['status'] in ('queued', 'running'), result
            time.sleep(.1)
        raise TimeoutError(expected)

    if test_retry:
        nifti = folder/'output/segCell.nii.gz'
        spare = nifti.with_suffix('.backup')
        nifti.rename(spare)
        try:
            api.action(job, '/shape-descriptors', expected=202)
            wait_for('failed')
            assert api.request(job['status_url'], token=token)['status'] == 'completed'
        finally:
            spare.rename(nifti)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(api.action, job, '/shape-descriptors', expected=202) for _ in range(2)]
        for request in requests:
            assert request.result()['status'] in ('queued', 'running')
    done = wait_for('completed')
    assert done['cell_count'] == state['cell_count']
    with output.open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0][0] == 'SegmentationLabel' and len(rows[0]) == 15
    assert rows[0][-2:] == ['VolumeUm3', 'SurfaceAreaUm2']
    assert all(float(row[-2]) > 0 and float(row[-1]) > 0 for row in rows[1:])
    assert len(rows) == done['cell_count'] + 1
    cached = subprocess.check_output(
        [CAPP/'.venv/bin/python', CAPP/'request_shape_descriptors.py', job['job_id'],
         '--api', api.base, '--wait'], env={**os.environ, 'CAPP_JOB_TOKEN': token}, text=True,
    )
    assert json.loads(cached) == done
    assert api.action(job, '/shape-descriptors') == done
    resource = api.base + job['status_url'] + '/files/shape_descriptors'
    with urlopen(Request(resource, headers={'Authorization': 'Bearer '+token})) as response:
        assert response.read() == output.read_bytes()
    assert (folder/'logs/shape_descriptors.log').read_text().count('Measuring segCell') == 1
    if test_retry:
        # Seed an old completed table to exercise the upgrade through the normal button request.
        with output.open('w', newline='') as stream:
            csv.writer(stream).writerows(row[:-2] for row in rows)
        legacy = dict(done)
        legacy.pop('table_version')
        legacy['sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
        (folder/'metadata/shape_descriptors.json').write_text(json.dumps(legacy))
        assert api.request(path, token=token)['status'] == 'not_requested'
        api.action(job, '/shape-descriptors', expected=202)
        refreshed = wait_for('completed')
        assert refreshed['sha256'] == done['sha256']
    print('passed on-demand shape descriptors, duplicate triggers and authenticated CSV download', flush=True)


def check_contacts(api, job, folder, *, injected_failure=False):
    import numpy as np

    path = job['status_url'] + '/contacts'
    token = job['job_token']
    output = folder/'output/contacts'
    initial = api.request(job['status_url'], token=token)
    previous_events = {
        event['id'] for event in api.request(
            job['status_url']+'/events?limit=500', token=token,
        )
    }
    assert initial['contacts']['status'] == 'not_requested'
    assert not output.exists()
    cache_path = folder/'output/contact_voxel_cache.npz'
    assert not cache_path.exists()
    assert not (folder/'logs/contacts.log').exists()
    api.request(path, method='POST', expected=401)
    api.request(path, token='wrong-owner', method='POST', expected=404)
    for artifact in ('contacts_gltf', 'contact_pairs', 'contact_masks'):
        api.request(job['status_url']+'/files/'+artifact, token=token, expected=404)

    def wait_for(expected):
        for _ in range(600):
            result = api.request(path, token=token)
            if result['status'] == expected:
                return result
            assert result['status'] in ('queued', 'running'), result
            time.sleep(.1)
        raise TimeoutError(expected)

    api.action(job, '/contacts', expected=202)
    first = wait_for('failed' if injected_failure else 'completed')
    # Optional analysis must leave the segmentation/glTF job completed.
    completed = api.request(job['status_url'], token=token)
    assert completed['status'] == 'completed'
    assert completed['shape_descriptors']['status'] == 'not_requested'
    progress = folder/'progress/contacts.json'
    assert json.loads(progress.read_text())['cache_reused'] is False
    cache_mtime = cache_path.stat().st_mtime_ns
    if injected_failure:
        assert first['error'] and not output.exists()
        (folder.parent.parent/'invalid-contacts').unlink()

    if injected_failure:
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [pool.submit(api.action, job, '/contacts', expected=202) for _ in range(2)]
            for request in requests:
                assert request.result()['status'] in ('queued', 'running')
    done = wait_for('completed')
    assert json.loads(progress.read_text())['cache_reused'] is injected_failure
    assert cache_path.stat().st_mtime_ns == cache_mtime
    audit = json.loads((folder/'metadata/job.json').read_text())
    assert audit['contact_cache']['path'] == 'output/contact_voxel_cache.npz'
    assert hashlib.sha256(cache_path.read_bytes()).hexdigest() == audit['contact_cache']['sha256']
    with np.load(cache_path, allow_pickle=False) as cache:
        assert cache['source_sha256'].item() == audit['nifti']['sha256']
        assert done['contact_pair_count'] == len(cache['pairs']) == 53
        assert done['contact_voxel_count'] == len(np.unique(cache['voxel_indices']))
    assert output.is_dir() and (output/'contacts.gltf').is_file()
    assert (folder/'output/segCell.nii.gz').is_file()
    assert api.action(job, '/contacts') == done
    for artifact, filename in (
        ('contacts_gltf', 'contacts.gltf'),
        ('contact_pairs', 'contact_pairs.csv'),
        ('contact_masks', 'pair_masks.zip'),
    ):
        resource = api.base + job['status_url'] + '/files/' + artifact
        with urlopen(Request(resource, headers={'Authorization': 'Bearer '+token})) as response:
            assert response.read() == (output/filename).read_bytes()
    commands = [entry['argv'] for entry in audit['commands']['contacts']]
    assert not any(Path(cmd[1]).name in ('precompute_contact_masks.py', 'export_contacts.py')
                   for cmd in commands)
    runs = [cmd for cmd in commands if cmd[1].endswith('nii2Con/run_contacts.py')]
    assert len(runs) == (2 if injected_failure else 1)
    contact_command = runs[-1]
    assert Path(contact_command[2]).resolve() == (folder/'output/segCell.nii.gz').resolve()
    if injected_failure:
        assert contact_command[contact_command.index('--cache-sha256') + 1] == audit['contact_cache']['sha256']
    assert '--contact-cache' in contact_command
    cache_argument = contact_command[contact_command.index('--contact-cache') + 1]
    assert Path(cache_argument).resolve() == cache_path.resolve()
    events = api.request(job['status_url']+'/events?limit=500', token=token)
    new_events = [entry for entry in events if entry['id'] not in previous_events]
    assert 'contacts' not in {entry['stage'] for entry in new_events}
    print('passed on-demand CTransformer contacts, retry, isolation and authenticated artifact downloads', flush=True)


def check_cmap_contacts(api, job, folder):
    path = job['status_url'] + '/cmap-contacts'
    token = job['job_token']
    output = folder / 'output/contact-area/contact_areas.csv'
    initial = api.request(job['status_url'], token=token)
    assert initial['cmap_contacts']['status'] == 'not_requested'
    assert not output.exists()
    api.request(path, method='POST', expected=401)
    api.request(path, token='wrong-owner', method='POST', expected=404)
    api.request(job['status_url'] + '/files/cmap_contact_areas', token=token, expected=404)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(api.action, job, '/cmap-contacts', expected=202) for _ in range(2)]
        for request in requests:
            assert request.result()['status'] in ('queued', 'running')
    for _ in range(300):
        state = api.request(path, token=token)
        if state['status'] == 'completed':
            break
        assert state['status'] in ('queued', 'running'), state
        time.sleep(.1)
    else:
        raise TimeoutError('cmap contact export')
    assert output.is_file()
    with output.open(newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert set(reader.fieldnames or ()) == {
        'LabelA', 'CellA', 'LabelB', 'CellB', 'ContactAreaUm2', 'ContactAreaVoxelUnits'
    }
    resource = api.base + job['status_url'] + '/files/cmap_contact_areas'
    with urlopen(Request(resource, headers={'Authorization': 'Bearer ' + token})) as response:
        assert response.read() == output.read_bytes()
    completed = api.request(job['status_url'], token=token)
    assert completed['status'] == 'completed'
    assert completed['cmap_contacts']['status'] == 'completed'
    assert completed['cmap_contacts']['contact_pair_count'] == len(rows)
    assert api.action(job, '/cmap-contacts') == completed['cmap_contacts']
    print('passed on-demand CMap contact CSV and authenticated download', flush=True)


def check_nuclei(api, job, folder):
    path = job['status_url'] + '/nuclei'
    token = job['job_token']
    output = folder/'output/nuclei'
    initial = api.request(job['status_url'], token=token)
    assert initial['nuclei']['status'] == 'not_requested'
    assert not output.exists() and not (folder/'logs/nuclei.log').exists()
    for artifact in ('pseudo_nuclei', 'nuclei_locations', 'nuclei_gltf'):
        api.request(job['status_url']+'/files/'+artifact, token=token, expected=404)
    api.request(path, method='POST', expected=401)
    api.request(path, token='wrong-owner', method='POST', expected=404)

    def wait_for(expected):
        for _ in range(300):
            result = api.request(path, token=token)
            if result['status'] == expected:
                return result
            assert result['status'] in ('queued', 'running'), result
            time.sleep(.1)
        raise TimeoutError(expected)

    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(api.action, job, '/nuclei', expected=202) for _ in range(2)]
        for request in requests:
            assert request.result()['status'] in ('queued', 'running', 'completed')
    done = wait_for('completed')
    assert done['nucleus_count'] >= 1
    assert done['workflow_version'] == 2
    pseudo = output/'pseudoRawNuc.nii.gz'
    locations = output/'nuclei_locations.csv'
    assert pseudo.is_file() and locations.is_file()
    import nibabel as nib
    assert nib.load(pseudo).shape == nib.load(folder/'output/segCell.nii.gz').shape
    with locations.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == done['nucleus_count'] and rows[0]['NucleusID'] == '1'
    scene = json.loads((output/'nuclei.gltf').read_text())
    cell_model = json.loads((folder/'output/gltf/model_info.json').read_text())
    nuclei_model = scene['scenes'][scene['scene']]['extras']
    for key in ('inputShapeIJK', 'sourceShapeIJK', 'sourceVoxelSizeUmIJK',
                'niftiVoxelSizeIJK', 'coordinateSpace', 'scalingApplied',
                'orientationMatrix', 'centerVolume'):
        assert nuclei_model[key] == cell_model[key], key
    assert {node['name'] for node in scene['nodes'] if 'mesh' in node} == {
        f"Nucleus {row['NucleusID']}" for row in rows}
    assert len(scene['meshes']) == len(rows)
    assert all(buffer['uri'].startswith('data:') for buffer in scene['buffers'])
    completed = api.request(job['status_url'], token=token)
    assert completed['status'] == 'completed' and completed['contacts']['status'] == 'completed'
    assert api.action(job, '/nuclei') == done
    for artifact, filename in (
        ('pseudo_nuclei', 'pseudoRawNuc.nii.gz'),
        ('nuclei_locations', 'nuclei_locations.csv'),
        ('nuclei_gltf', 'nuclei.gltf'),
    ):
        resource = api.base + job['status_url'] + '/files/' + artifact
        with urlopen(Request(resource, headers={'Authorization': 'Bearer '+token})) as response:
            assert response.read() == (output/filename).read_bytes()
    manifest = json.loads((folder/'metadata/nuclei.json').read_text())
    assert manifest['artifacts']['pseudo_nuclei'].startswith('output/nuclei/')
    print('passed on-demand pseudo-nuclei generation, nii2NucLoc CSV and downloads', flush=True)


def check_embsam(api, data):
    trace = b'cell,time,x,y,z\nAB,58,20,20,6\n'
    job = api.upload(fixture([(10, 10, .4)] * 12), trace,
                     method='EmbSAM', timepoint=58, xy_spacing_um=.1, z_spacing_um=.4,
                     embsam_data_shape='24,24,24', embsam_device='mps')
    state = api.wait(job, 'completed')
    folder = data / job['job_id']
    assert state['method'] == 'EmbSAM' and state['cell_count'] == state['mesh_count'] == 1
    assert (folder/'output/EmbSAM/result/Example_058/Example_058_AB.nii.gz').is_file()
    assert (folder/'output/cells.json').is_file() and (folder/'output/geometry.json').is_file()
    summary_path = folder/'output/pipeline_summary.json'
    summary = json.loads(summary_path.read_text())
    assert summary['status'] == 'completed' and summary['pipeline'] == 'EmbSAM'
    assert summary['parameters']['embsam_data_shape'] == [24, 24, 24]
    assert summary['parameters']['embsam_device'] == 'mps'
    assert {'metadata', 'embsam', 'gltf'} <= {stage['name'] for stage in summary['stages']}
    assert {'EmbSAM.py', 'Capp.embsam_adapter.compose'} <= {item['name'] for item in summary['functions']}
    assert {'nifti', 'gltf', 'embsam_cells', 'embsam_geometry'} <= set(summary['outputs'])
    resource = api.base + job['status_url'] + '/files/pipeline_summary'
    with urlopen(Request(resource, headers={'Authorization': 'Bearer '+job['job_token']})) as response:
        assert json.loads(response.read()) == summary
    print('passed EmbSAM segmentation adapter, glTF handoff and pipeline summary download', flush=True)


def run_checks(api, data, env):
    sys.path.insert(0, str(CAPP))
    from controller.calibration import resolve_spacing

    manual, sources, required = resolve_spacing({
        'requested_spacing': {'xy_spacing_um': .09, 'z_spacing_um': .42},
        'spacing_from_metadata': {'xy_spacing_um': False, 'z_spacing_um': False},
        'measured': {'xy_spacing_um': .091061998, 'z_spacing_um': .713349},
        'calibration_issues': {},
    })
    assert manual == {'xy_spacing_um': .09, 'z_spacing_um': .42}
    assert set(sources.values()) == {'user'} and not required
    measured, sources, required = resolve_spacing({
        'requested_spacing': {'xy_spacing_um': .09, 'z_spacing_um': .42},
        'spacing_from_metadata': {'xy_spacing_um': False, 'z_spacing_um': True},
        'measured': {'xy_spacing_um': .091061998, 'z_spacing_um': .713349},
        'calibration_issues': {},
    })
    assert measured == {'xy_spacing_um': .09, 'z_spacing_um': .713349}
    assert sources == {'xy_spacing_um': 'user', 'z_spacing_um': 'tiff_metadata'} and not required
    _, _, required = resolve_spacing({
        'requested_spacing': {'xy_spacing_um': None, 'z_spacing_um': .42},
        'spacing_from_metadata': {'xy_spacing_um': True, 'z_spacing_um': False},
        'measured': {'z_spacing_um': .713349},
        'calibration_issues': {'xy_spacing_um': ['missing calibration']},
    })
    assert set(required) == {'xy_spacing_um'}
    print('passed per-axis user and TIFF spacing precedence', flush=True)

    trace=b'cell,time,x,y,z\nAB,58,20,20,6\n'
    calib=(10,10,.4)
    good=fixture([calib]*12)
    before = set(data.iterdir()) if data.exists() else set()
    api.upload(good, trace, z_spacing_um=.42, expected=422)
    api.upload(good, trace, xy_spacing_um=.1, expected=422)
    assert (set(data.iterdir()) if data.exists() else set()) == before
    for name,z,rows,diagnostic in [
        ('bad ZIP',b'not a zip',trace,'zip'),
        ('missing CSV field',good,b'cell,time,x,y\nAB,58,20,20\n','missing columns'),
        ('missing plane',fixture([calib,calib],[1,3]),trace,'consecutive'),
        ('invalid trace',good,b'cell,time,x,y,z\nAB,58,100,20,6\n','outside')]:
        j=api.upload(z,rows,xy_spacing_um=.1,z_spacing_um=.4)
        s=api.wait(j,'failed');assert s['stage']=='metadata' and diagnostic in s['error'].lower(),s
        assert (data/j['job_id']/'logs/metadata.log').stat().st_size
        summary = json.loads((data/j['job_id']/'output/pipeline_summary.json').read_text())
        assert summary['status'] == 'failed' and summary['errors']
        assert summary['stages'][-1]['name'] == 'metadata'
        assert summary['stages'][-1]['status'] == 'failed'
        assert any(function['status'] == 'failed' for function in summary['functions'])
        print('passed',name,flush=True)

    gap=fixture([(None,None,None)]*12)
    with ThreadPoolExecutor() as pool:
        jobs=list(pool.map(lambda _:api.upload(
            gap,trace,xy_from_metadata=True,z_from_metadata=True,
        ),range(2)))
    assert jobs[0]['job_id']!=jobs[1]['job_id']
    for j in jobs:
        s=api.wait(j,'waiting_for_input')
        assert set(s['required_input'])=={'xy_spacing_um','z_spacing_um'}
        assert not (data/j['job_id']/'logs/cmap.log').exists()
    api.request(jobs[0]['status_url'],token=jobs[1]['job_token'],expected=404)
    api.action(jobs[0],'/shape-descriptors',expected=409)
    api.action(jobs[0],'/contacts',expected=409)
    api.action(jobs[0],'/nuclei',expected=409)
    api.request(jobs[0]['status_url']+'/files/tiff_report',token=jobs[1]['job_token'],expected=404)
    api.request('/jobs/not-a-uuid',token=jobs[0]['job_token'],expected=422)
    api.action(jobs[1],'/cancel')
    assert api.wait(jobs[1],'cancelled')['status']=='cancelled'
    print('passed duplicate submissions, ownership and cancellation',flush=True)

    anis=api.upload(fixture([(10,20,.4)]*12),trace,xy_spacing_um=.1,z_spacing_um=.4)
    s=api.wait(anis,'waiting_for_input');assert 'xy_spacing_um' in s['required_input']
    inconsistent=api.upload(fixture([calib]*11+[(10,10,.5)]),trace,
                             xy_spacing_um=.1,z_from_metadata=True)
    s=api.wait(inconsistent,'waiting_for_input');assert 'z_spacing_um' in s['required_input']
    def confirm(j,xy,z,expected=202):
        return api.action(j,'/calibration',data=json.dumps({'xy_spacing_um':xy,'z_spacing_um':z}).encode(),
                          headers={'Content-Type':'application/json'},expected=expected)
    confirm(anis,.1,.4,422); confirm(inconsistent,None,0,422)
    api.action(anis,'/cancel');api.action(inconsistent,'/cancel')
    print('passed ambiguous, anisotropic and invalid calibration',flush=True)

    j=jobs[0];d=data/j['job_id']
    # Force a real, reversible CMap output failure in this test job only.
    output=d/'output/segCell.nii.gz';output.mkdir()
    confirm(j,.1,.4)
    s=api.wait(j,'failed');assert s['stage']=='cmap' and (d/'logs/cmap.log').stat().st_size
    output.rmdir()
    # The isolated worker adds this test config to the real exporter command.
    # Its singular orientation matrix must produce an exporter failure.
    invalid_config = data.parent/'invalid-export.json'
    invalid_config.write_text(json.dumps({'orientation_matrix':[[0,0,0]]*3}))
    api.action(j,'/retry',expected=202)
    s=api.wait(j,'failed'); assert s['stage']=='gltf' and (d/'logs/gltf.log').stat().st_size
    api.request(j['status_url']+'/files/gltf',token=j['job_token'],expected=404)
    digest=hashlib.sha256(output.read_bytes()).hexdigest()
    assert 'invertible' in s['error'], s
    invalid_config.unlink()
    api.action(j,'/retry',expected=202)
    s=api.wait(j,'completed');assert s['mesh_count']==s['cell_count']==1
    summary=json.loads((d/'output/pipeline_summary.json').read_text())
    assert summary['status']=='completed' and summary['pipeline']=='CMap'
    assert summary['result']['pipeline']=='CMap' and summary['result']['cell_count']==1
    assert {'metadata','cmap','gltf'} <= {stage['name'] for stage in summary['stages']}
    assert any(function['name'].endswith('run_cmap.py') for function in summary['functions'])
    assert any(function['name'].endswith('export_labels.py') for function in summary['functions'])
    assert {'nifti','gltf','model_info','tiff_report'} <= set(summary['outputs'])
    assert digest==hashlib.sha256(output.read_bytes()).hexdigest()
    events=api.request(j['status_url']+'/events?limit=500',token=j['job_token'])
    assert {e['stage'] for e in events}=={'metadata','cmap','gltf'}
    assert {e['status'] for e in events}>={'queued','running','failed','waiting_for_input','completed'}
    assert any(e['stage_progress'].get('pages_done')==12 for e in events)
    assert any(e['stage_progress'].get('meshes_done')==1 for e in events)
    print('passed calibration resume, CMap and glTF failures, retry, event stream and validated artifacts',flush=True)
    # Simulate a worker crash after validation but before publishing completion.
    # Remove only this fixture's Redis snapshot and recover from its audit files.
    fault = ("from controller.store import change,client,job_dir; import sys; j=job_dir(sys.argv[1]); "
             "change(j,allow_terminal=True,status='running',stage='gltf',percent=99,error=None); "
             "client.delete('capp:job:'+j.name)")
    subprocess.run([CAPP/'.venv/bin/python','-c',fault,j['job_id']],env=env,cwd=CAPP,check=True)
    subprocess.run([CAPP/'.venv/bin/python','-m','controller.recover'],env=env,cwd=CAPP,check=True)
    api.wait(j,'completed')
    audit=json.loads((d/'metadata/job.json').read_text())
    cmap_commands = [c['argv'] for c in audit['commands']['cmap'] if c['argv'][1].endswith('run_cmap.py')]
    assert cmap_commands and '--tiff-metadata-csv' in cmap_commands[-1]
    exports=[c for c in audit['commands']['gltf'] if c['argv'][1].endswith('export_labels.py')]
    assert len(exports)==2  # the failed and successful calls; recovery reused the validated scene
    assert digest==hashlib.sha256(output.read_bytes()).hexdigest()
    print('passed stale running job recovery, restored Redis snapshot and cached output verification',flush=True)
    check_cmap_contacts(api, j, d)
    check_shapes(api, j, d, test_retry=True)
    check_embsam(api, data)


def run_ctransformer_checks(api, data, env):
    before = set(data.iterdir())
    for method in ('CMap', 'invalid'):
        try:
            api.upload(b'placeholder', method=method)
        except AssertionError as error:
            assert '422' in str(error), error
        else:
            raise AssertionError(f'Invalid upload accepted for {method}')
    assert set(data.iterdir()) == before
    print('passed method selection and required CMap trace', flush=True)

    invalid = data.parent / 'invalid-contacts'
    invalid.touch()
    job = api.upload((ROOT/'ExampleData/WT_Sample4/WT_Sample4-T031.zip').read_bytes(),
                     method='CTransformer', timepoint=31, xy_spacing_um=.09, z_spacing_um=.42)
    folder = data / job['job_id']
    state = api.wait(job, 'completed')
    assert state['cell_count'] == state['mesh_count'] == 17
    assert not (folder/'input/tracing.csv').exists()
    digest = hashlib.sha256((folder/'output/segCell.nii.gz').read_bytes()).hexdigest()
    assert not (folder/'output/contacts').exists()
    assert not (folder/'logs/contacts.log').exists()
    assert api.request(job['status_url'], token=job['job_token'])['contacts']['status'] == 'not_requested'
    api.request(job['status_url']+'/files/contacts_gltf', token=job['job_token'], expected=404)
    assert state['method'] == 'CTransformer' and state['percent'] == 100, state
    assert digest == hashlib.sha256((folder/'output/segCell.nii.gz').read_bytes()).hexdigest()
    assert len((folder/'metadata/tiff_planes.csv').read_text().splitlines()) == 93
    audit = json.loads((folder/'metadata/job.json').read_text())
    assert audit['measured']['z_spacing_um'] != audit['z_spacing_um']
    assert audit['z_spacing_um'] == .42
    assert audit['spacing_sources'] == {'xy_spacing_um': 'user', 'z_spacing_um': 'user'}
    raw_membrane = folder/audit['raw_membrane']['path']
    assert raw_membrane.is_file()
    assert hashlib.sha256(raw_membrane.read_bytes()).hexdigest() == audit['raw_membrane']['sha256']
    runner_commands = [c['argv'] for c in audit['commands']['ctransformer']
                       if c['argv'][1].endswith('run_ctransformer.py')]
    assert len(runner_commands) == 1
    spacing_index = runner_commands[0].index('--spacing-um')
    assert runner_commands[0][spacing_index + 1:spacing_index + 3] == ['0.09', '0.42']
    assert 'contacts' not in audit.get('commands', {})
    api.action(job, '/cmap-contacts', expected=409)
    assert audit['model']['network'] == 'MDFNetBin'
    events = api.request(job['status_url']+'/events?limit=500', token=job['job_token'])
    assert {e['stage'] for e in events} == {'metadata', 'ctransformer', 'gltf'}
    assert '--contact-cache' not in runner_commands[0]
    assert 'contact_cache' not in audit
    assert not (folder/'output/contact_voxel_cache.npz').exists()
    assert not (folder/'progress/contact_cache.json').exists()
    print('passed CTransformer segmentation and cell glTF with contact computation deferred', flush=True)

    # A pre-refactor job parked at the contacts stage recovers as completed glTF.
    legacy_state = (
        "from controller.store import change,job_dir; import sys; "
        "change(job_dir(sys.argv[1]),allow_terminal=True,status='running',"
        "stage='contacts',percent=85,error=None)"
    )
    subprocess.run([CAPP/'.venv/bin/python','-c',legacy_state,job['job_id']],
                   env=env,cwd=CAPP,check=True)
    subprocess.run([CAPP/'.venv/bin/python','-m','controller.recover'],
                   env=env,cwd=CAPP,check=True)
    state = api.request(job['status_url'], token=job['job_token'])
    assert state['status'] == 'completed' and state['contacts']['status'] == 'not_requested'
    assert not (folder/'output/contacts').exists()
    print('passed recovery of a pre-refactor contact stage without contact export', flush=True)
    check_contacts(api, job, folder, injected_failure=True)
    check_shapes(api, job, folder)
    check_nuclei(api, job, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ctransformer', action='store_true', help='Also run the real WT_Sample4 TP031 CTransformer job')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='capp-acceptance-') as tmp:
        workspace=Path(tmp); data=workspace/'Data'
        port, redis_port=free_port(), free_port()
        env={**os.environ,'CAPP_DATA':str(data),'CAPP_PORT':str(port),'CAPP_REDIS':f'redis://127.0.0.1:{redis_port}'}
        with (workspace/'services.log').open('w') as log:
            services=[]
            def start(command):
                services.append(subprocess.Popen(list(map(str,command)),cwd=CAPP,env=env,stdout=log,stderr=log))
            try:
                start(['redis-server','--bind','127.0.0.1','--port',redis_port,'--dir',workspace,'--save','','--appendonly','no'])
                # Test-only command interception, confined to this temporary worker.
                shim = """from pathlib import Path
import os
import json
from controller import tasks
import controller.nuclei as nuclei
import nibabel as nib
import numpy as np
execute = tasks.execute
def inject_export_config(job, stage, manifest, argv, *args, **kwargs):
    config = Path(os.environ['CAPP_DATA']).parent/'invalid-export.json'
    if Path(argv[1]).name == 'export_labels.py' and config.is_file():
        argv = [*argv,'--config',config]
    if str(argv[1]).endswith('nii2Con/run_contacts.py') and (config.parent/'invalid-contacts').is_file():
        argv = [*argv,'--surface-level','1.5']
    if Path(argv[1]).name == 'run_embsam.py':
        from embsam_adapter import compose
        def option(name):
            return str(argv[argv.index(name) + 1])
        timepoint = int(option('--timepoint'))
        rootname = option('--rootname')
        shape = tuple(int(value) for value in option('--data-shape').split(','))
        source_index = argv.index('--source-shape')
        source_shape = tuple(int(argv[source_index + offset]) for offset in (1, 2, 3))
        spacing_index = argv.index('--spacing-um')
        spacing = tuple(float(argv[spacing_index + offset]) for offset in (1, 2, 3))
        masks = Path(option('--output-embsam'))/'result'/f'{rootname}{timepoint:03d}'
        masks.mkdir(parents=True, exist_ok=True)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[4:-4, 4:-4, 4:-4] = 1
        nib.save(nib.Nifti1Image(mask, np.eye(4)), masks/f'{rootname}{timepoint:03d}_AB.nii.gz')
        compose(masks, f'{rootname}{timepoint:03d}_', Path(argv[4]),
                Path(option('--cells-json')), Path(option('--geometry-json')),
                source_shape, spacing, Path(argv[3]), timepoint)
        work = Path(option('--work-dir'))
        execution = work/'embsam_execution.json'
        execution.parent.mkdir(parents=True, exist_ok=True)
        execution.write_text(json.dumps({
            'status':'completed',
            'parameters':{'data_shape':shape,'device':option('--device')},
            'functions':[{'name':'EmbSAM.py','status':'completed'},
                         {'name':'EmbSAM.denoise_pipeline','status':'completed'},
                         {'name':'EmbSAM.boundary_localization_pipeline','status':'completed'},
                         {'name':'EmbSAM.segment_anything','status':'completed'},
                         {'name':'Capp.embsam_adapter.compose','status':'completed'}],
        }))
        Path(option('--progress-file')).write_text(json.dumps({'status':'completed','stage':'done','percent':100}))
        manifest.setdefault('commands', {}).setdefault(stage, []).append({'at':'acceptance-test','argv':list(map(str,argv))})
        tasks.save_manifest(job, manifest)
        return 0
    return execute(job,stage,manifest,argv,*args,**kwargs)
tasks.execute = inject_export_config

real_nuclei_run = nuclei._run
def inject_nuclei_command(command, cwd, log, lock_fd, *, job):
    if Path(command[1]).name == 'test.py':
        image = Path(command[command.index('--image') + 1])
        assert image.is_file() and image.name == 'pseudo_input.nii.gz'
        full_segmentation = image.parents[1] / 'segCell.nii.gz'
        assert full_segmentation.is_file()
        shape = nib.load(image).shape
        assert all(reduced < original for reduced, original in zip(shape, nib.load(full_segmentation).shape))
        output = Path(command[command.index('--result') + 1])
        volume = np.zeros(shape, dtype=np.float32)
        for fraction in (0.3, 0.7):
            center = tuple(int(length * fraction) for length in shape)
            start = tuple(max(0, coordinate - 5) for coordinate in center)
            stop = tuple(min(length, coordinate + 6) for length, coordinate in zip(shape, center))
            region = tuple(slice(a, b) for a, b in zip(start, stop))
            grid = np.ogrid[tuple(slice(a, b) for a, b in zip(start, stop))]
            distance = sum((axis - coordinate) ** 2 for axis, coordinate in zip(grid, center))
            volume[region][distance <= 25] = 255
        output.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(volume, np.eye(4)), output)
        return 0
    return real_nuclei_run(command, cwd, log, lock_fd, job=job)
nuclei._run = inject_nuclei_command
tasks.app.worker_main(['worker','--pool=solo','--concurrency=1','-l','INFO'])
"""
                start([CAPP/'.venv/bin/python','-c',shim])
                start([CAPP/'.venv/bin/uvicorn','controller.api:api','--port',port])
                api=Client(f'http://127.0.0.1:{port}')
                for _ in range(100):
                    try:
                        if api.request('/health')['redis']:
                            break
                    except OSError:
                        time.sleep(.1)
                run_checks(api,data,env)
                if args.ctransformer:
                    run_ctransformer_checks(api, data, env)
            except Exception:
                print((workspace/'services.log').read_text()[-2200:],file=sys.stderr)
                raise
            finally:
                for service in reversed(services):
                    service.terminate();service.wait(timeout=60)


if __name__=='__main__':
    main()
