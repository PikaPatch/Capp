"""Atomic, user-facing audit record for every Capp pipeline run."""

from datetime import datetime

from .files import checksum, read_json, write_json
from .store import now

SUMMARY = 'output/pipeline_summary.json'


def _path(job):
    return job / SUMMARY


def initialize(job, manifest):
    summary = {
        'schema_version': 1,
        'job_id': manifest['job_id'],
        'status': 'queued',
        'pipeline': manifest.get('method', 'CMap'),
        'workflow': {'application': 'Capp', 'version': 1},
        'parameters': {
            key: manifest.get(key) for key in (
                'sample', 'requested_timepoint', 'requested_spacing',
                'spacing_from_metadata', 'embsam_data_shape', 'embsam_device',
            ) if key in manifest
        },
        'inputs': {
            name: {'path': f'input/{name}', 'sha256': digest}
            for name, digest in manifest.get('input_checksums', {}).items()
        },
        'functions': [],
        'stages': [],
        'outputs': {},
        'errors': [],
        'created_at': now(),
        'updated_at': now(),
    }
    write_json(_path(job), summary)
    return summary


def update(job, **changes):
    path = _path(job)
    summary = read_json(path) if path.is_file() else {
        'schema_version': 1, 'job_id': job.name, 'functions': [], 'stages': [],
        'outputs': {}, 'errors': [],
    }
    summary.update(changes)
    summary['updated_at'] = now()
    write_json(path, summary)
    return summary


def function(job, name, *, status='completed', details=None):
    path = _path(job)
    summary = read_json(path) if path.is_file() else {
        'schema_version': 1, 'job_id': job.name, 'status': 'completed',
        'functions': [], 'stages': [], 'outputs': {}, 'errors': [],
        'created_at': now(),
    }
    entry = {'name': name, 'status': status, 'at': now()}
    if details:
        entry['details'] = details
    summary.setdefault('functions', []).append(entry)
    summary['updated_at'] = now()
    write_json(_path(job), summary)
    return summary


def stage(job, name, status, *, details=None, error=None):
    path = _path(job)
    summary = read_json(path) if path.is_file() else {
        'schema_version': 1, 'job_id': job.name, 'status': 'completed',
        'functions': [], 'stages': [], 'outputs': {}, 'errors': [],
        'created_at': now(),
    }
    stages = summary.setdefault('stages', [])
    active = next((item for item in reversed(stages) if item['name'] == name and item['status'] == 'running'), None)
    if status == 'running':
        stages.append({'name': name, 'status': status, 'started_at': now(), **({'details': details} if details else {})})
    elif active:
        started = datetime.fromisoformat(active['started_at'])
        completed = datetime.fromisoformat(now())
        active['status'] = status
        active['completed_at'] = completed.isoformat()
        active['elapsed_seconds'] = round((completed - started).total_seconds(), 3)
        if details:
            active['details'] = details
        if error:
            active['error'] = error
    else:
        stages.append({'name': name, 'status': status, 'at': now(), **({'error': error} if error else {})})
    if error and not any(item.get('stage') == name and item.get('error') == error for item in summary.setdefault('errors', [])):
        summary['errors'].append({'stage': name, 'error': error, 'at': now()})
    summary['updated_at'] = now()
    write_json(_path(job), summary)
    return summary


def record_outputs(job, outputs):
    summary = read_json(_path(job))
    summary.setdefault('outputs', {}).update({
        name: {'path': relative, 'sha256': checksum(job / relative)}
        for name, relative in outputs.items()
        if (job / relative).is_file()
    })
    summary['updated_at'] = now()
    write_json(_path(job), summary)
    return summary


def finish(job, status, *, error=None):
    changes = {'status': status, 'completed_at': now() if status in ('completed', 'failed', 'cancelled') else None}
    if error:
        changes['errors'] = read_json(_path(job)).get('errors', []) + [{'stage': 'pipeline', 'error': error, 'at': now()}]
    return update(job, **changes)


def record_result(job, result):
    summary = read_json(_path(job))
    summary['result'] = {**summary.get('result', {}), **result}
    summary['updated_at'] = now()
    write_json(_path(job), summary)
    return summary
