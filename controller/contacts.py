"""On-demand CTransformer contact export state and worker."""
from .files import checksum, read_json, write_json
from .store import CAPP, CONTACT_ARTIFACTS, effective_segmentation, lock, manifest, now
from . import pipeline_summary as audit

CONTACT_STATE = 'metadata/contacts.json'


def contact_status(job):
    path = job / CONTACT_STATE
    if not path.is_file():
        job_manifest = manifest(job)
        saved = job_manifest.get('contact_artifacts', job_manifest.get('artifacts', {}))
        legacy = {name: saved[name] for name in CONTACT_ARTIFACTS if name in saved}
        if len(legacy) == len(CONTACT_ARTIFACTS) and all(
            (job / entry['path']).is_file() for entry in legacy.values()
        ):
            info = read_json(job / legacy['contact_model_info']['path'])
            return {
                'status': 'completed',
                'contact_pair_count': info['contactPairCount'],
                'contact_voxel_count': info['contactVoxelUnionCount'],
                'artifacts': {name: entry['path'] for name, entry in legacy.items()},
                'artifact_sha256': {name: entry['sha256'] for name, entry in legacy.items()},
            }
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
            if not output.is_file():
                return {**state, 'status': 'failed',
                        'error': 'A contact artifact is missing or has changed.'}
    return state


def set_contact_status(job, status, **fields):
    state = {'status': status, 'updated_at': now(), **fields}
    write_json(job / CONTACT_STATE, state)
    return state


def update_contact_progress(job, data):
    return set_contact_status(
        job, 'running', percent=data.get('percent', 0),
        stage_progress={key: data[key] for key in (
            'stage', 'percent', 'pairs_done', 'pairs_total', 'cells_done', 'cells_total'
        ) if key in data},
    )


def run_contact_export(job):
    with lock(job, 'contacts-worker') as handle:
        with lock(job, 'contacts-request'):
            if contact_status(job)['status'] not in ('queued', 'running'):
                return
            set_contact_status(job, 'running', stage_progress={'stage': 'starting'}, percent=0)
        log_path = job / 'logs/contacts.log'
        audit.stage(job, 'contacts', 'running')
        try:
            m = manifest(job)
            if m.get('method') not in ('CTransformer', 'CShaper'):
                raise ValueError('Contact export is available only for CTransformer and CShaper jobs.')
            from .tasks import export_contacts
            result = export_contacts(
                job, m, lock_fd=handle.fileno(),
                progress_callback=lambda data: update_contact_progress(job, data),
            )
            source = effective_segmentation(job)
            set_contact_status(job, 'completed', percent=100, stage_progress={'stage': 'done'},
                               input_path=str(source.relative_to(job)), input_sha256=checksum(source),
                               **result)
            audit.stage(job, 'contacts', 'completed', details={
                'contact_pair_count': result.get('contact_pair_count'),
                'contact_voxel_count': result.get('contact_voxel_count'),
            })
            audit.record_outputs(job, result.get('artifacts', {}))
        except Exception as error:
            with log_path.open('a') as log:
                print(f'{now()} {type(error).__name__}: {error}', file=log)
            set_contact_status(job, 'failed', error=str(error)[:1500])
            audit.stage(job, 'contacts', 'failed', error=str(error)[:1500])
            audit.record_outputs(job, {
                name: relative for name, relative in CONTACT_ARTIFACTS.items()
                if (job / relative).is_file()
            })
