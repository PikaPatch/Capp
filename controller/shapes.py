"""On-demand cell measurements for an already validated segmentation."""
import csv
import subprocess

import nibabel as nib
import numpy as np

from .files import checksum, read_json, write_json
from .store import ARTIFACTS, CAPP, ROOT, effective_segmentation, lock, now
from . import pipeline_summary as audit

SHAPE_CSV = 'output/Morphology/shape_descriptors.csv'
SHAPE_STATE = 'metadata/shape_descriptors.json'
SHAPE_TABLE_VERSION = 2


def shape_status(job):
    path = job / SHAPE_STATE
    if not path.is_file():
        return {'status': 'not_requested'}
    state = read_json(path)
    if state['status'] == 'completed':
        if state.get('table_version', 1) < SHAPE_TABLE_VERSION:
            return {'status': 'not_requested'}
        source = effective_segmentation(job)
        if (not source.is_file()
                or state.get('input_path') != str(source.relative_to(job))
                or state.get('input_sha256') != checksum(source)):
            return {'status': 'not_requested'}
        output = job / SHAPE_CSV
        if not output.is_file() or checksum(output) != state['sha256']:
            return {**state, 'status': 'failed', 'error': 'The shape descriptor CSV is missing or has changed.'}
    return state


def set_shape_status(job, status, **fields):
    state = {'status': status, 'updated_at': now(), **fields}
    write_json(job / SHAPE_STATE, state)
    return state


def measure_shapes(job):
    with lock(job, 'shape-worker') as handle:
        with lock(job, 'shape-request'):
            if shape_status(job)['status'] not in ('queued', 'running'):
                return
            set_shape_status(job, 'running')
        log_path = job / 'logs/shape_descriptors.log'
        source = effective_segmentation(job)
        audit.stage(job, 'shape_descriptors', 'running', details={'input': str(source.relative_to(job))})
        try:
            input_sha256 = checksum(source)
            output = job / SHAPE_CSV
            with log_path.open('a') as log:
                print(f'{now()} Measuring {source.name}', file=log, flush=True)
                command = [CAPP/'.venv/bin/python', CAPP/'tools/nii212/shape_descriptors.py', source, output]
                result = subprocess.run(
                    [str(value) for value in command], stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(handle.fileno(),),
                )
            audit.function(job, 'nii212.shape_descriptors.calculate_shape_descriptors',
                           status='failed' if result.returncode else 'completed', details={
                'argv': [str(value) for value in command], 'return_code': result.returncode,
            })
            if result.returncode:
                raise ValueError(f'nii212 exited with code {result.returncode}. See logs/shape_descriptors.log.')
            with output.open(newline='') as stream:
                reader = csv.DictReader(stream)
                if (reader.fieldnames or [])[-2:] != ['VolumeUm3', 'SurfaceAreaUm2']:
                    raise ValueError('The morphology CSV is missing calibrated volume or surface area.')
                count = sum(1 for _ in reader)
            values = np.asanyarray(nib.load(str(source)).dataobj)
            expected_count = int(np.unique(values[values > 0]).size)
            if count != expected_count:
                raise ValueError(f'CSV contains {count} cells. Expected {expected_count}.')
            set_shape_status(job, 'completed', cell_count=count, path=SHAPE_CSV, table_version=SHAPE_TABLE_VERSION,
                             sha256=checksum(output), nifti_sha256=input_sha256,
                             input_path=str(source.relative_to(job)), input_sha256=input_sha256)
            audit.stage(job, 'shape_descriptors', 'completed', details={'cell_count': count})
            audit.function(job, 'nii212.shape_descriptors.validate_csv', details={
                'output': SHAPE_CSV, 'cell_count': count, 'columns': reader.fieldnames,
            })
            audit.record_outputs(job, {'shape_descriptors': SHAPE_CSV})
        except Exception as error:
            with log_path.open('a') as log:
                print(f'{now()} {error}', file=log)
            set_shape_status(job, 'failed', error=str(error))
            audit.stage(job, 'shape_descriptors', 'failed', error=str(error))
            if (job / SHAPE_CSV).is_file():
                audit.record_outputs(job, {'shape_descriptors': SHAPE_CSV})
