"""On-demand m2nGAN pseudo-nuclei and nii2NucLoc export."""
import csv
import os
import subprocess
import tempfile
import time
from pathlib import Path

from .files import checksum, read_json, write_json
from .store import CAPP, ROOT, effective_segmentation, lock, manifest, now
from . import pipeline_summary as audit

NUCLEI_STATE = 'metadata/nuclei.json'
NUCLEI_ARTIFACTS = {
    'pseudo_nuclei': 'output/nuclei/pseudoRawNuc.nii.gz',
    'nuclei_locations': 'output/nuclei/nuclei_locations.csv',
    'nuclei_gltf': 'output/nuclei/nuclei.gltf',
}
M2NGAN = ROOT / 'm2nGAN'
PYTHON = ROOT / 'CTransformer/.venv/bin/python'
TOOLS_PYTHON = CAPP / '.venv/bin/python'
CHECKPOINT = M2NGAN / 'ckpts/m2nCGAN/experiment_name/latest_net_G_A_pre.pth'
WORKFLOW_VERSION = 2


def nuclei_status(job):
    path = job / NUCLEI_STATE
    if not path.is_file():
        return {'status': 'not_requested'}
    state = read_json(path)
    if state['status'] == 'completed':
        if state.get('workflow_version') != WORKFLOW_VERSION:
            return {**state, 'status': 'failed',
                    'error': 'This result used the previous m2nGAN input workflow. Run again to regenerate it.'}
        for name, relative in state.get('artifacts', {}).items():
            output = job / relative
            expected = state.get('artifact_sha256', {}).get(name)
            if not output.is_file() or expected is None or checksum(output) != expected:
                return {**state, 'status': 'failed',
                        'error': 'A nuclei artifact is missing or has changed.'}
        source = effective_segmentation(job)
        if (not source.is_file()
                or state.get('input_path') != str(source.relative_to(job))
                or state.get('input_sha256') != checksum(source)):
            return {**state, 'status': 'failed',
                    'error': 'The segmentation changed. Run pseudo-nuclei analysis again.'}
    return state


def set_nuclei_status(job, status, **fields):
    # Carry the prediction checksum across queueing, worker restarts and export retries.
    if status != 'completed' and (job / NUCLEI_STATE).is_file():
        previous = read_json(job / NUCLEI_STATE)
        if previous.get('workflow_version') == WORKFLOW_VERSION:
            digest = previous.get('artifact_sha256', {}).get('pseudo_nuclei') or previous.get('pseudo_sha256')
            if digest and 'pseudo_sha256' not in fields:
                fields.update(workflow_version=WORKFLOW_VERSION, pseudo_sha256=digest)
    state = {'status': status, 'updated_at': now(), **fields}
    write_json(job / NUCLEI_STATE, state)
    return state


def _run(command, cwd, log, lock_fd, *, job):
    argv = [str(value) for value in command]
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, pass_fds=(lock_fd,),
            env={**os.environ, 'PYTORCH_ENABLE_MPS_FALLBACK': '1'},
        )
        try:
            result = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    except Exception as error:
        audit.function(job, argv[1] if len(argv) > 1 else argv[0], status='failed', details={
            'argv': argv, 'elapsed_seconds': round(time.monotonic() - started, 3),
            'error': str(error),
        })
        raise
    audit.function(job, argv[1] if len(argv) > 1 else argv[0],
                   status='failed' if result else 'completed', details={
        'argv': argv, 'return_code': result,
        'elapsed_seconds': round(time.monotonic() - started, 3),
    })
    return result


def predict_nuclei(job, segmentation, timepoint, staging, pseudo, log, lock_fd):
    model_input = staging / 'pseudo_input.nii.gz'
    model_output = staging / 'model_output.nii.gz'
    checkpoints = staging / 'checkpoints'
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f'Missing m2nGAN checkpoint: {CHECKPOINT}')
    print(f'{now()} Preparing CellAtlas-style m2nGAN input from {segmentation}',
          file=log, flush=True)
    set_nuclei_status(job, 'running', percent=5,
                      stage_progress={'stage': 'preparing_model_input'})
    result = _run([
        PYTHON, CAPP / 'm2ngan_cellatlas.py', 'prepare', segmentation, model_input,
        '--timepoint', timepoint,
    ], ROOT, log, lock_fd, job=job)
    if result:
        raise RuntimeError(f'm2nGAN input preparation exited with code {result}')
    if not model_input.is_file():
        raise RuntimeError('m2nGAN input preparation did not create its NIfTI volume.')
    set_nuclei_status(job, 'running', percent=10,
                      stage_progress={'stage': 'generating_pseudo_nuclei'})
    print(f'{now()} Running m2nGAN on reduced input {model_input}', file=log, flush=True)
    result = _run([
        PYTHON, M2NGAN / 'test.py', '--image', model_input,
        '--result', model_output, '--checkpoint', CHECKPOINT,
        '--gpu_ids', '-1', '--checkpoints_dir', checkpoints,
        '--name', 'nuclei_inference',
    ], M2NGAN, log, lock_fd, job=job)
    if result:
        raise RuntimeError(f'm2nGAN exited with code {result}')
    if not model_output.is_file():
        raise RuntimeError('m2nGAN completed without creating its output NIfTI volume.')
    set_nuclei_status(job, 'running', percent=75,
                      stage_progress={'stage': 'restoring_output_grid'})
    result = _run([
        PYTHON, CAPP / 'm2ngan_cellatlas.py', 'restore', segmentation,
        model_output, pseudo,
    ], ROOT, log, lock_fd, job=job)
    if result:
        raise RuntimeError(f'm2nGAN output restoration exited with code {result}')
    if not pseudo.is_file():
        raise RuntimeError('m2nGAN output restoration did not create pseudoRawNuc.nii.gz.')


def export_nuclei_model(job, staging, labels, locations, log, lock_fd):
    cell_model = read_json(job / 'output/gltf/model_info.json')
    # Match the cell scene as originally exported, including its orientation.
    config = staging / 'mesh_config.json'
    write_json(config, {
        'source_shape_ijk': cell_model['sourceShapeIJK'],
        'source_voxel_size_um_ijk': cell_model['sourceVoxelSizeUmIJK'],
        'orientation_matrix': cell_model['orientationMatrix'],
        'center_volume': cell_model['centerVolume'],
        'surface_level': cell_model['surfaceLevel'],
    })
    with locations.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    names = staging / 'nucleus_names.json'
    write_json(names, [
        {'segmentationLabel': int(row['NucleusID']), 'name': f"Nucleus {row['NucleusID']}",
         'nucleusXYZ': [float(row[key]) for key in ('VoxelY', 'VoxelX', 'VoxelZ')]}
        for row in rows
    ])
    scene = staging / 'mesh'
    result = _run([
        TOOLS_PYTHON, CAPP / 'tools/nii2gltf/export_labels.py',
        labels, scene, '--config', config, '--cells', names, '--method', 'm2nGAN',
        '--sample', cell_model['sample'], '--timepoint', cell_model['timepoint'],
        '--source-shape', *cell_model['sourceShapeIJK'],
        '--source-voxel-size-um', *cell_model['sourceVoxelSizeUmIJK'],
    ], ROOT, log, lock_fd, job=job)
    if result:
        raise RuntimeError(f'Nuclei glTF export exited with code {result}')
    exported = read_json(scene / 'locations.json')
    if (read_json(scene / 'model_info.json')['inputShapeIJK'] != cell_model['inputShapeIJK']
            or [(mesh['segmentationLabel'], mesh['voxelCount']) for mesh in exported]
            != [(int(row['NucleusID']), int(row['VoxelCount'])) for row in rows]):
        raise ValueError('Nuclei meshes do not match the job grid and location CSV.')
    return scene / 'aligned.gltf', len(rows)


def generate_nuclei(job):
    with lock(job, 'nuclei-worker') as handle:
        with lock(job, 'nuclei-request'):
            if nuclei_status(job)['status'] not in ('queued', 'running'):
                return
            running = set_nuclei_status(job, 'running', percent=0, stage_progress={'stage': 'starting'})
        log_path = job / 'logs/nuclei.log'
        audit.stage(job, 'pseudo_nuclei', 'running')
        try:
            m = manifest(job)
            if m.get('method') not in ('CTransformer', 'CShaper'):
                raise ValueError('Pseudo-nuclei generation is available only for CTransformer and CShaper jobs.')
            timepoint = m['timepoint']
            segmentation = effective_segmentation(job)
            if not segmentation.is_file():
                raise ValueError('The effective cell segmentation is missing.')
            if not PYTHON.is_file():
                raise FileNotFoundError(f'Missing CTransformer Python environment: {PYTHON}')
            output_dir = job / 'output/nuclei'
            output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='nuclei-', dir=output_dir.parent) as temporary:
                staging = Path(temporary)
                labels = staging / 'nuclei_labels.nii.gz'
                pseudo = job / NUCLEI_ARTIFACTS['pseudo_nuclei']
                locations = staging / 'nuclei_locations.csv'
                with log_path.open('a') as log:
                    if pseudo.is_file() and running.get('pseudo_sha256') == checksum(pseudo):
                        print(f'{now()} Reusing validated pseudo-nuclei prediction', file=log, flush=True)
                    else:
                        restored = staging / pseudo.name
                        predict_nuclei(job, segmentation, timepoint, staging, restored, log, handle.fileno())
                        restored.replace(pseudo)
                    digest = checksum(pseudo)
                    set_nuclei_status(job, 'running', percent=85, workflow_version=WORKFLOW_VERSION,
                                      pseudo_sha256=digest,
                                      stage_progress={'stage': 'locating_nuclei'})
                    result = _run([
                        TOOLS_PYTHON, CAPP / 'tools/nii2NucLoc/raw_nuc_to_csv.py',
                        pseudo, '--output', locations, '--labels-output', labels,
                    ], ROOT, log, handle.fileno(), job=job)
                    if result:
                        raise RuntimeError(f'nii2NucLoc exited with code {result}')
                    set_nuclei_status(job, 'running', percent=95, stage_progress={'stage': 'exporting_nuclei_gltf'})
                    model, count = export_nuclei_model(job, staging, labels, locations, log, handle.fileno())
                    audit.function(job, 'nii2gltf.export_labels', details={'nucleus_count': count})
                hashes = {'pseudo_nuclei': digest}
                for name, staged in (('nuclei_locations', locations), ('nuclei_gltf', model)):
                    target = job / NUCLEI_ARTIFACTS[name]
                    staged.replace(target)
                    hashes[name] = checksum(target)
            set_nuclei_status(job, 'completed', percent=100,
                              stage_progress={'stage': 'done'}, workflow_version=WORKFLOW_VERSION,
                              nucleus_count=count,
                              artifacts=NUCLEI_ARTIFACTS, artifact_sha256=hashes,
                              input_path=str(segmentation.relative_to(job)), input_sha256=checksum(segmentation))
            audit.stage(job, 'pseudo_nuclei', 'completed', details={'nucleus_count': count})
            audit.record_outputs(job, NUCLEI_ARTIFACTS)
        except Exception as error:
            with log_path.open('a') as log:
                print(f'{now()} {type(error).__name__}: {error}', file=log)
            set_nuclei_status(job, 'failed', error=str(error)[:1500])
            audit.stage(job, 'pseudo_nuclei', 'failed', error=str(error)[:1500])
            audit.record_outputs(job, {
                name: relative for name, relative in NUCLEI_ARTIFACTS.items()
                if (job / relative).is_file()
            })
