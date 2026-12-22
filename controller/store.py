"""Job files, locks and Redis snapshots for a single shared job filesystem."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
import json
from pathlib import Path
from uuid import UUID
import redis

from .files import read_json, write_json

CAPP = Path(__file__).resolve().parents[1]
ROOT = CAPP.parent
DATA = Path(os.environ.get('CAPP_DATA', ROOT / 'Data')).resolve()
REDIS = os.environ.get('CAPP_REDIS', 'redis://127.0.0.1:6381').rstrip('/')
client = redis.Redis.from_url(REDIS + '/0', decode_responses=True)
RETENTION = 30 * 86400
TERMINAL = {'completed', 'failed', 'cancelled'}
ARTIFACTS = {'nifti':'output/segCell.nii.gz', 'gltf':'output/gltf/aligned.gltf',
             'locations':'output/gltf/locations.json', 'model_info':'output/gltf/model_info.json',
             'tiff_report':'metadata/tiff_planes.csv'}
EMBSAM_ARTIFACTS = {
    'embsam_cells': 'output/cells.json',
    'embsam_geometry': 'output/geometry.json',
}
CTRANSFORMER_ARTIFACTS = {'membrane': 'output/segMemb.nii.gz'}
CONTACT_ARTIFACTS = {
    'contacts_gltf': 'output/contacts/contacts.gltf',
    'contact_pairs': 'output/contacts/contact_pairs.csv',
    'contact_pairs_json': 'output/contacts/contact_pairs.json',
    'contact_model_info': 'output/contacts/model_info.json',
    'contact_voxels': 'output/contacts/contact_voxels_union.nii.gz',
    'contact_pair_ids': 'output/contacts/contact_pair_ids.nii.gz',
    'contact_overlaps': 'output/contacts/overlapping_contact_voxels.nii.gz',
    'contact_masks': 'output/contacts/pair_masks.zip',
}


def artifacts_for(m, *, include_contacts=False):
    artifacts = dict(ARTIFACTS)
    if m.get('method') in ('CTransformer', 'CShaper'):
        artifacts.update(CTRANSFORMER_ARTIFACTS)
        if include_contacts:
            artifacts.update(CONTACT_ARTIFACTS)
    if m.get('method') == 'EmbSAM':
        artifacts.update(EMBSAM_ARTIFACTS)
    return artifacts


def now():
    return datetime.now(timezone.utc).isoformat()


def job_dir(job_id):
    return DATA / str(UUID(str(job_id)))


def manifest(job):
    return read_json(job / 'metadata/job.json')


def effective_segmentation(job):
    """Return the latest user-approved cell segmentation for analysis."""
    corrected = job / 'output/segCell.Cor.nii.gz'
    if corrected.is_file():
        return corrected
    return job / ARTIFACTS['nifti']
def save_manifest(job, data):
    write_json(job / 'metadata/job.json', data)


@contextmanager
def lock(job, name, blocking=True):
    with (job / f'.{name}.lock').open('a') as handle:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(handle, flags)
        yield handle


def snapshot(job):
    key = f'capp:job:{job.name}'
    fields = client.hgetall(key)
    if fields:
        return {k:json.loads(v) for k,v in fields.items()}
    return read_json(job / 'metadata/status.json')


def change(job, *, allow_terminal=False, only_status=None, **updates):
    """Serialize transitions, then update the Redis hash and stream together."""
    with lock(job, 'status'):
        path = job / 'metadata/status.json'
        old = read_json(path) if path.is_file() else {}
        if only_status and old.get('status') not in only_status:
            return False
        if not allow_terminal and old.get('status') in TERMINAL:
            return False
        state = {**old, **updates, 'updated_at':now(), 'job_id':job.name}
        write_json(path, state)
        push(job, state)
        return True


def push(job, state):
    key = f'capp:job:{job.name}'
    events = key + ':events'
    event = {k:state.get(k) for k in ('updated_at','status','stage','percent','stage_progress','error','required_input')}
    with client.pipeline(transaction=True) as pipe:
        pipe.hset(key, mapping={k:json.dumps(v, allow_nan=False) for k,v in state.items()})
        pipe.xadd(events, {'event':json.dumps(event)}, maxlen=2048, approximate=True)
        for name in (key, events):
            if state['status'] in TERMINAL:
                pipe.expire(name, RETENTION)
            else:
                pipe.persist(name)
        pipe.execute()
