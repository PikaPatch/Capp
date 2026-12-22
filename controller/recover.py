"""Requeue unfinished jobs after restart; active workers retain their file locks."""
from datetime import datetime, timezone
import json

from .files import read_json
from .contacts import CONTACT_STATE, contact_status
from .cmap_contacts import CMAP_CONTACT_STATE, cmap_contact_status
from .nuclei import NUCLEI_STATE, nuclei_status
from .shapes import SHAPE_STATE, shape_status
from .store import DATA, RETENTION, TERMINAL, change, client, lock, push
from .tasks import (enqueue, export_contact_voxels, finalize_legacy_contact_stage,
                    export_cmap_contacts, run_nuclei, run_shape_descriptors)


def recover():
    for path in DATA.glob('*/metadata/status.json'):
        job = path.parent.parent
        try:
            with lock(job,'worker',blocking=False):
                with lock(job,'status'):
                    state = read_json(path)
                    age = (datetime.now(timezone.utc) - datetime.fromisoformat(state['updated_at'])).total_seconds()
                    current = client.hget(f'capp:job:{job.name}', 'updated_at')
                    # Restore lost/outdated snapshots, respecting terminal retention.
                    if (state['status'] not in TERMINAL or age < RETENTION) and (
                            current is None or json.loads(current) != state['updated_at']):
                        push(job,state)
                if state['status'] in ('running','queued'):
                    if state['stage'] == 'contacts':
                        if finalize_legacy_contact_stage(job, read_json(job/'metadata/job.json')):
                            print(f'{job.name} completed validated glTF; contacts remain unrequested')
                        else:
                            change(job, only_status={'running','queued'}, status='failed',
                                   stage='gltf', error='Stored glTF validation failed during contact-stage recovery.')
                    elif change(job,only_status={'running','queued'},status='queued',
                              stage_progress={'stage':'recovered'},error=None):
                        enqueue(job,state['stage'])
                        print(f'{job.name} requeued {state["stage"]}')
                elif state['status'] == 'completed' and (job / SHAPE_STATE).exists():
                    with lock(job, 'shape-worker', blocking=False), lock(job, 'shape-request'):
                        if shape_status(job)['status'] in ('queued', 'running'):
                            run_shape_descriptors.delay(job.name)
                if state['status'] == 'completed' and (job / CONTACT_STATE).exists():
                    with lock(job, 'contacts-worker', blocking=False), lock(job, 'contacts-request'):
                        if contact_status(job)['status'] in ('queued', 'running'):
                            export_contact_voxels.delay(job.name)
                if state['status'] == 'completed' and (job / CMAP_CONTACT_STATE).exists():
                    with lock(job, 'cmap-contacts-worker', blocking=False), lock(job, 'cmap-contacts-request'):
                        if cmap_contact_status(job)['status'] in ('queued', 'running'):
                            export_cmap_contacts.delay(job.name)
                if state['status'] == 'completed' and (job / NUCLEI_STATE).exists():
                    with lock(job, 'nuclei-worker', blocking=False), lock(job, 'nuclei-request'):
                        if nuclei_status(job)['status'] in ('queued', 'running'):
                            run_nuclei.delay(job.name)
        except BlockingIOError:
            continue


if __name__ == '__main__':
    recover()
