"""On-demand CMap contact-area CSV export."""

import subprocess
import time

from .files import checksum, read_json, write_json
from .store import CAPP, ROOT, effective_segmentation, lock, manifest, now
from . import pipeline_summary as audit

CMAP_CONTACT_STATE = 'metadata/cmap_contacts.json'
CMAP_CONTACT_ARTIFACTS = {
    'cmap_contact_areas': 'output/contact-area/contact_areas.csv',
    'cmap_contact_summary': 'output/contact-area/summary.json',
}


def cmap_contact_status(job):
    path = job / CMAP_CONTACT_STATE
    if not path.is_file():
        return {'status': 'not_requested'}
    state = read_json(path)
    if state['status'] == 'completed':
        source = effective_segmentation(job)
        if (not source.is_file()
                or state.get('input_path') != str(source.relative_to(job))
                or state.get('input_sha256') != checksum(source)):
            return {'status': 'not_requested'}
        for name, relative in state.get('artifacts', {}).items():
            output = job / relative
            expected = state.get('artifact_sha256', {}).get(name)
            if not output.is_file() or expected is None or checksum(output) != expected:
                return {**state, 'status': 'failed',
                        'error': 'A CMap contact artifact is missing or has changed.'}
    return state


def set_cmap_contact_status(job, status, **fields):
    state = {'status': status, 'updated_at': now(), **fields}
    write_json(job / CMAP_CONTACT_STATE, state)
    return state


def update_progress(job, data):
    return set_cmap_contact_status(
        job, 'running', percent=data.get('percent', 0),
        stage_progress={key: data[key] for key in (
            'stage', 'percent', 'pairs_done', 'pairs_total'
        ) if key in data},
    )


def run_cmap_contact_export(job):
    with lock(job, 'cmap-contacts-worker') as handle:
        with lock(job, 'cmap-contacts-request'):
            if cmap_contact_status(job)['status'] not in ('queued', 'running'):
                return
            set_cmap_contact_status(job, 'running', percent=0,
                                    stage_progress={'stage': 'starting'})
        log_path = job / 'logs/cmap_contacts.log'
        audit.stage(job, 'cmap_contacts', 'running')
        try:
            m = manifest(job)
            if m.get('method', 'CMap') != 'CMap':
                raise ValueError('CMap contact export is available only for CMap jobs.')
            segmentation = effective_segmentation(job)
            tracing = job / 'input/tracing.csv'
            verified = m.get('nifti', {})
            if not segmentation.is_file():
                raise ValueError('The effective cell segmentation is missing.')
            if not tracing.is_file() or checksum(tracing) != m['input_checksums'].get('tracing.csv'):
                raise ValueError('The tracing CSV differs from the submitted CMap input.')
            output_dir = job / 'output/contact-area'
            output_dir.mkdir(parents=True, exist_ok=True)
            progress = job / 'progress/cmap_contacts.json'
            command = [
                CAPP / '.venv/bin/python', CAPP / 'tools/nii2ConCMap/run_contacts.py',
                segmentation, tracing, output_dir,
                '--timepoint', m['timepoint'],
                '--source-shape', *m['source_shape'],
                '--progress-file', progress,
            ]
            started = time.monotonic()
            with log_path.open('a') as log:
                set_cmap_contact_status(job, 'running', percent=5,
                                        stage_progress={'stage': 'calculating_contact_areas'})
                process = subprocess.Popen(
                    [str(value) for value in command], cwd=ROOT,
                    stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(handle.fileno(),),
                )
                try:
                    while process.poll() is None:
                        if progress.is_file():
                            update_progress(job, read_json(progress))
                        process.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    while process.poll() is None:
                        if progress.is_file():
                            update_progress(job, read_json(progress))
                        try:
                            process.wait(timeout=.25)
                        except subprocess.TimeoutExpired:
                            continue
                if progress.is_file():
                    update_progress(job, read_json(progress))
                if process.returncode:
                    audit.function(job, 'nii2ConCMap.run_contacts', status='failed', details={
                        'argv': [str(value) for value in command], 'return_code': process.returncode,
                    })
                    raise RuntimeError(f'nii2ConCMap exited with code {process.returncode}')
            audit.function(job, 'nii2ConCMap.run_contacts', details={
                'argv': [str(value) for value in command], 'elapsed_seconds': round(time.monotonic() - started, 3),
                'timepoint': m['timepoint'], 'spacing_um': [m['xy_spacing_um'], m['xy_spacing_um'], m['z_spacing_um']],
            })
            artifacts = {
                name: {'path': relative, 'sha256': checksum(job / relative)}
                for name, relative in CMAP_CONTACT_ARTIFACTS.items()
            }
            summary = read_json(job / CMAP_CONTACT_ARTIFACTS['cmap_contact_summary'])
            set_cmap_contact_status(
                job, 'completed', percent=100, stage_progress={'stage': 'done'},
                contact_pair_count=summary.get('contactPairCount', 0),
                input_path=str(segmentation.relative_to(job)), input_sha256=checksum(segmentation),
                artifacts={name: entry['path'] for name, entry in artifacts.items()},
                artifact_sha256={name: entry['sha256'] for name, entry in artifacts.items()},
            )
            audit.stage(job, 'cmap_contacts', 'completed', details={'contact_pair_count': summary.get('contactPairCount', 0)})
            audit.record_outputs(job, CMAP_CONTACT_ARTIFACTS)
        except Exception as error:
            with log_path.open('a') as log:
                print(f'{now()} {type(error).__name__}: {error}', file=log)
            set_cmap_contact_status(job, 'failed', error=str(error)[:1500])
            audit.stage(job, 'cmap_contacts', 'failed', error=str(error)[:1500])
            audit.record_outputs(job, {
                name: relative for name, relative in CMAP_CONTACT_ARTIFACTS.items()
                if (job / relative).is_file()
            })
