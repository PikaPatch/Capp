"""Local multipart job submission, ownership-checked polling and artifacts."""
import hashlib
import hmac
import json
import re
import math
import os
import secrets
import shutil
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from kombu.exceptions import OperationalError
from pydantic import BaseModel, Field

from .store import (DATA, artifacts_for, change, client, job_dir, lock, manifest,
                    now, save_manifest, snapshot)
from .contacts import contact_status, set_contact_status
from .editor import router as editor_router
from .cmap_contacts import CMAP_CONTACT_ARTIFACTS, cmap_contact_status, set_cmap_contact_status
from .files import checksum
from .nuclei import NUCLEI_ARTIFACTS, nuclei_status, set_nuclei_status
from .shapes import SHAPE_CSV, set_shape_status, shape_status
from .pipeline_summary import initialize as initialize_pipeline_summary
from . import pipeline_summary as audit
from .tasks import (enqueue, export_contact_voxels, finalize_legacy_contact_stage,
                    export_cmap_contacts, run_nuclei, run_shape_descriptors)

api = FastAPI(title='Capp segmentation jobs')
api.include_router(editor_router)
web_origins = [origin.strip() for origin in os.environ.get(
    'CAPP_WEB_ORIGINS', 'http://127.0.0.1:5175,http://localhost:5175'
).split(',') if origin.strip()]
api.add_middleware(
    CORSMiddleware,
    allow_origins=web_origins,
    allow_credentials=False,
    allow_methods=['GET', 'POST', 'OPTIONS'],
    allow_headers=['Authorization', 'Content-Type'],
)
bearer = HTTPBearer(auto_error=False)


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def owned(job_id: UUID, auth: HTTPAuthorizationCredentials = Depends(bearer)):
    job = job_dir(job_id)
    if auth is None:
        raise HTTPException(401,'Supply the job token in the Authorization bearer header')
    if not (job/'metadata/job.json').is_file() or not hmac.compare_digest(
            manifest(job)['owner_hash'], token_hash(auth.credentials)):
        raise HTTPException(404,'Job not found')
    return job


def spacing_preferences(xy, z, xy_from_metadata, z_from_metadata):
    requested = {'xy_spacing_um': xy, 'z_spacing_um': z}
    from_metadata = {
        'xy_spacing_um': xy_from_metadata,
        'z_spacing_um': z_from_metadata,
    }
    for field, value in requested.items():
        if from_metadata[field]:
            continue
        if value is None or not math.isfinite(value) or value <= 0:
            raise HTTPException(422, f'Supply a positive finite {field} in micrometers or select TIFF metadata')
    return requested, from_metadata


@api.get('/health')
def health():
    return {'redis':client.ping()}


@api.post('/jobs',status_code=202)
def create_job(membrane: UploadFile = File(...), tracing: UploadFile | None = File(None),
               method: str = Form('CMap'),
               sample: str | None = Form(None, max_length=160), timepoint: int | None = Form(None),
               xy_spacing_um: float | None = Form(None), z_spacing_um: float | None = Form(None),
               xy_from_metadata: bool = Form(False), z_from_metadata: bool = Form(False),
               embsam_data_shape: str | None = Form(None), embsam_device: str = Form('auto')):
    if method not in ('CMap', 'CTransformer', 'CShaper', 'EmbSAM'):
        raise HTTPException(422, 'Use method CMap, CTransformer, CShaper or EmbSAM')
    if method in ('CMap', 'EmbSAM') and tracing is None:
        raise HTTPException(422, f'{method} requires a tracing CSV with cell,time,x,y,z columns')
    if embsam_device not in ('auto', 'cpu', 'mps', 'cuda'):
        raise HTTPException(422, 'EmbSAM device must be auto, cpu, mps or cuda')
    if embsam_data_shape:
        try:
            shape_values = tuple(int(value.strip()) for value in embsam_data_shape.split(','))
        except ValueError:
            raise HTTPException(422, 'EmbSAM data shape must be three comma-separated integers')
        if len(shape_values) != 3 or min(shape_values) <= 0:
            raise HTTPException(422, 'EmbSAM data shape must be three positive comma-separated integers')
        embsam_data_shape = list(shape_values)
    requested_spacing, spacing_from_metadata = spacing_preferences(
        xy_spacing_um, z_spacing_um, xy_from_metadata, z_from_metadata,
    )
    token = secrets.token_urlsafe(32)
    DATA.mkdir(parents=True, exist_ok=True)
    job = job_dir(uuid4())
    job.mkdir(mode=0o700)
    try:
        for subdir in ('input','metadata','progress','output','logs'):
            (job/subdir).mkdir()
        hashes = {}
        uploads = [('membrane.zip', membrane)]
        if tracing is not None:
            uploads.append(('tracing.csv', tracing))
        for filename, upload in uploads:
            digest = hashlib.sha256()
            with (job/'input'/filename).open('xb') as target:
                for chunk in iter(lambda:upload.file.read(1024*1024), b''):
                    target.write(chunk)
                    digest.update(chunk)
            hashes[filename] = digest.hexdigest()
        created = now()
        save_manifest(job, dict(job_id=job.name, owner_hash=token_hash(token), created_at=created,
                                method=method, sample=sample.strip() if sample else None, requested_timepoint=timepoint,
                                requested_spacing=requested_spacing,
                                spacing_from_metadata=spacing_from_metadata,
                                embsam_data_shape=embsam_data_shape,
                                embsam_device=embsam_device,
                                input_checksums=hashes))
        initialize_pipeline_summary(job, manifest(job))
    except Exception:
        shutil.rmtree(job)
        raise
    change(job,status='queued',stage='metadata',percent=0,created_at=created,stage_progress={},method=method,
           input_checksums=hashes,required_input={},error=None,output_paths={})
    enqueue(job,'metadata')
    return JSONResponse({'job_id':job.name,'status':'queued','job_token':token,'status_url':f'/jobs/{job.name}'},
                        status_code=202, headers={'Cache-Control':'no-store'})


@api.get('/jobs/{job_id}')
def status(job=Depends(owned)):
    state = snapshot(job)
    if state['status'] == 'completed':
        shapes = shape_status(job)
        state['shape_descriptors'] = shapes
        if shapes['status'] == 'completed':
            state['output_paths'] = {**state.get('output_paths', {}), 'shape_descriptors': SHAPE_CSV}
        if state.get('method') in ('CTransformer', 'CShaper'):
            state['contacts'] = contact_status(job)
            if state['contacts']['status'] == 'completed':
                state['output_paths'] = {
                    **state.get('output_paths', {}),
                    **state['contacts'].get('artifacts', {}),
                }
            state['nuclei'] = nuclei_status(job)
            if state['nuclei']['status'] == 'completed':
                state['output_paths'] = {
                    **state.get('output_paths', {}),
                    **state['nuclei'].get('artifacts', {}),
                }
        elif state.get('method', 'CMap') == 'CMap':
            state['cmap_contacts'] = cmap_contact_status(job)
            if state['cmap_contacts']['status'] == 'completed':
                state['output_paths'] = {**state.get('output_paths', {}),
                                         **state['cmap_contacts'].get('artifacts', {})}
    return state


@api.get('/jobs/{job_id}/shape-descriptors')
def measurements(job=Depends(owned)):
    return shape_status(job)


@api.post('/jobs/{job_id}/shape-descriptors', status_code=202)
def request_measurements(job=Depends(owned)):
    if snapshot(job)['status'] != 'completed':
        raise HTTPException(409, 'Complete the segmentation job before calculating shape descriptors.')
    with lock(job, 'shape-request'):
        state = shape_status(job)
        if state['status'] == 'completed':
            return JSONResponse(state, status_code=200)
        if state['status'] in ('queued', 'running'):
            return state
        state = set_shape_status(job, 'queued')
        try:
            run_shape_descriptors.delay(job.name)
        except OperationalError:
            message = 'Could not queue shape descriptors. Retry when the worker broker is available.'
            set_shape_status(job, 'failed', error=message)
            raise HTTPException(503, message)
        return state


@api.get('/jobs/{job_id}/contacts')
def contacts(job=Depends(owned)):
    return contact_status(job)


@api.post('/jobs/{job_id}/contacts', status_code=202)
def request_contacts(job=Depends(owned)):
    state = snapshot(job)
    if state.get('method') not in ('CTransformer', 'CShaper'):
        raise HTTPException(409, 'Contact export is available for CTransformer and CShaper jobs.')
    if state['status'] != 'completed':
        raise HTTPException(409, 'Complete the segmentation glTF job before exporting contacts.')
    with lock(job, 'contacts-request'):
        current = contact_status(job)
        if current['status'] == 'completed':
            return JSONResponse(current, status_code=200)
        if current['status'] in ('queued', 'running'):
            return current
        current = set_contact_status(job, 'queued')
        try:
            export_contact_voxels.delay(job.name)
        except OperationalError:
            message = 'Could not queue contact export. Retry when the worker broker is available.'
            set_contact_status(job, 'failed', error=message)
            raise HTTPException(503, message)
        return current


@api.get('/jobs/{job_id}/cmap-contacts')
def cmap_contacts(job=Depends(owned)):
    return cmap_contact_status(job)


@api.post('/jobs/{job_id}/cmap-contacts', status_code=202)
def request_cmap_contacts(job=Depends(owned)):
    state = snapshot(job)
    if state.get('method', 'CMap') != 'CMap':
        raise HTTPException(409, 'CMap contact export is available only for CMap jobs.')
    if state['status'] != 'completed':
        raise HTTPException(409, 'Complete the CMap glTF job before exporting contacts.')
    with lock(job, 'cmap-contacts-request'):
        current = cmap_contact_status(job)
        if current['status'] == 'completed':
            return JSONResponse(current, status_code=200)
        if current['status'] in ('queued', 'running'):
            return current
        current = set_cmap_contact_status(job, 'queued')
        try:
            export_cmap_contacts.delay(job.name)
        except OperationalError:
            message = 'Could not queue CMap contact export. Retry when the worker broker is available.'
            set_cmap_contact_status(job, 'failed', error=message)
            raise HTTPException(503, message)
        return current


@api.get('/jobs/{job_id}/nuclei')
def nuclei(job=Depends(owned)):
    return nuclei_status(job)


@api.post('/jobs/{job_id}/nuclei', status_code=202)
def request_nuclei(job=Depends(owned)):
    state = snapshot(job)
    if state.get('method') not in ('CTransformer', 'CShaper'):
        raise HTTPException(409, 'Pseudo-nuclei generation is available for CTransformer and CShaper jobs.')
    if state['status'] != 'completed':
        raise HTTPException(409, 'Complete the segmentation glTF job before generating pseudo-nuclei.')
    with lock(job, 'nuclei-request'):
        current = nuclei_status(job)
        if current['status'] == 'completed' and 'nuclei_gltf' in current.get('artifacts', {}):
            return JSONResponse(current, status_code=200)
        if current['status'] in ('queued', 'running'):
            return current
        current = set_nuclei_status(job, 'queued')
        try:
            run_nuclei.delay(job.name)
        except OperationalError:
            message = 'Could not queue pseudo-nuclei generation. Retry when the worker broker is available.'
            set_nuclei_status(job, 'failed', error=message)
            raise HTTPException(503, message)
        return current


@api.get('/jobs/{job_id}/events')
def events(job=Depends(owned), after: str='0-0', limit: int=100):
    if not re.fullmatch(r'\d+-\d+',after) or not 1 <= limit <= 500:
        raise HTTPException(422,'Use a Redis stream cursor and a limit of 1 to 500')
    records = client.xrange(f'capp:job:{job.name}:events',min='('+after,count=limit)
    return [{'id':i,**json.loads(fields['event'])} for i,fields in records]


class Calibration(BaseModel):
    xy_spacing_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    z_spacing_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)


@api.post('/jobs/{job_id}/calibration',status_code=202)
def calibrate(values: Calibration, job=Depends(owned)):
    if snapshot(job)['status'] != 'waiting_for_input':
        raise HTTPException(409,'Job is not waiting for calibration')
    with lock(job,'worker'):
        m = manifest(job)
        if snapshot(job)['status'] != 'waiting_for_input':
            raise HTTPException(409,'Job is not waiting for calibration')
        supplied = values.model_dump(exclude_none=True)
        if not supplied:
            raise HTTPException(422, 'Supply a positive spacing for each requested field')
        if m['anisotropic']:
            raise HTTPException(422,'Resample to square XY pixels and submit the corrected stack as a new job')
        required = set(snapshot(job).get('required_input', {}))
        if not required.issubset(supplied):
            missing = ', '.join(sorted(required - set(supplied)))
            raise HTTPException(422, f'Supply spacing for {missing}')
        requested = m.get('requested_spacing', {})
        from_metadata = m.get('spacing_from_metadata', {})
        for field, value in supplied.items():
            requested[field] = value
            from_metadata[field] = False
        m['requested_spacing'] = requested
        m['spacing_from_metadata'] = from_metadata
        save_manifest(job,m)
        if not change(job,only_status={'waiting_for_input'},status='queued',stage='metadata',percent=0,
                      stage_progress={},required_input={},error=None):
            raise HTTPException(409,'Job state changed')
        enqueue(job,'metadata')
    return snapshot(job)


@api.post('/jobs/{job_id}/retry',status_code=202)
def retry(job=Depends(owned)):
    if snapshot(job)['status'] != 'failed':
        raise HTTPException(409,'Only failed jobs can be retried')
    with lock(job,'worker'):
        state = snapshot(job)
        if state['stage'] == 'contacts':
            m = manifest(job)
            if finalize_legacy_contact_stage(job, m, allow_terminal=True):
                return snapshot(job)
            if change(job, allow_terminal=True, only_status={'failed'}, status='queued',
                      stage='gltf', error=None, stage_progress={}):
                enqueue(job, 'gltf')
            return snapshot(job)
        if not change(job,allow_terminal=True,only_status={'failed'},status='queued',error=None,stage_progress={}):
            raise HTTPException(409,'Only failed jobs can be retried')
        enqueue(job,state['stage'])
    audit.update(job, status='queued')
    return snapshot(job)


@api.post('/jobs/{job_id}/cancel')
def cancel(job=Depends(owned)):
    if not change(job,only_status={'queued','running','waiting_for_input'},status='cancelled',error=None):
        raise HTTPException(409,'Job already finished')
    audit.finish(job, 'cancelled')
    return snapshot(job)


@api.get('/jobs/{job_id}/files/{artifact}')
def artifact(artifact: str, job=Depends(owned)):
    state = snapshot(job)
    job_manifest = manifest(job)
    artifacts = artifacts_for(job_manifest)
    if artifact == 'pipeline_summary':
        path = job / 'output/pipeline_summary.json'
        if not path.is_file():
            raise HTTPException(404, 'Pipeline summary is not available')
        return FileResponse(path, filename=path.name)
    if artifact == 'shape_descriptors' and shape_status(job)['status'] == 'completed':
        artifacts[artifact] = SHAPE_CSV
    analysis = {}
    if (artifact in artifacts_for(job_manifest, include_contacts=True)
            and artifact not in artifacts):
        analysis = contact_status(job)
    if analysis.get('status') == 'completed':
        artifacts[artifact] = analysis.get('artifacts', {}).get(
            artifact, artifacts_for(job_manifest, include_contacts=True)[artifact])
    cmap_analysis = {}
    if artifact in CMAP_CONTACT_ARTIFACTS:
        cmap_analysis = cmap_contact_status(job)
        if cmap_analysis.get('status') == 'completed':
            artifacts[artifact] = cmap_analysis.get('artifacts', {}).get(
                artifact, CMAP_CONTACT_ARTIFACTS[artifact])
    if artifact in NUCLEI_ARTIFACTS:
        nuclei = nuclei_status(job)
        if nuclei['status'] == 'completed' and artifact in nuclei.get('artifacts', {}):
            artifacts[artifact] = NUCLEI_ARTIFACTS[artifact]
            analysis = nuclei
    if artifact in cmap_analysis.get('artifacts', {}):
        analysis = cmap_analysis
    ready = state['status']=='completed' or (artifact=='tiff_report' and state['status']=='waiting_for_input')
    if artifact not in artifacts or not ready:
        raise HTTPException(404,'Artifact not available')
    path = job/artifacts[artifact]
    if not path.is_file():
        raise HTTPException(404,'Artifact missing')
    if artifact in analysis.get('artifacts', {}):
        expected = analysis.get('artifact_sha256', {}).get(artifact)
        if expected is None or checksum(path) != expected:
            raise HTTPException(409, 'Analysis artifact failed its integrity check.')
    return FileResponse(path, filename=path.name)
