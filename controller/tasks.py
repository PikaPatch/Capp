"""Celery stages. All paths are server-generated and CLI calls use argv."""
from contextvars import ContextVar
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

from celery import Celery
from redis.exceptions import RedisError

from .files import checksum, read_json
from .calibration import resolve_spacing
from .contacts import run_contact_export as perform_contact_export
from .cmap_contacts import run_cmap_contact_export as perform_cmap_contact_export
from .nuclei import generate_nuclei
from .shapes import measure_shapes
from . import pipeline_summary as audit
from .store import (ARTIFACTS, CONTACT_ARTIFACTS, CAPP, ROOT, REDIS, artifacts_for, change,
                    effective_segmentation, job_dir, lock, manifest,
                    now, save_manifest, snapshot)
from tiff_stack import EMBRYO

app = Celery('capp', broker=REDIS+'/1', backend=REDIS+'/2')
visibility = int(os.environ.get('CAPP_VISIBILITY_SECONDS', 24*3600))
app.conf.update(task_default_queue='capp', worker_concurrency=1, worker_prefetch_multiplier=1,
                task_acks_late=True, task_reject_on_worker_lost=True, task_ignore_result=True,
                accept_content=['json'], task_serializer='json', visibility_timeout=visibility,
                broker_transport_options={'visibility_timeout':visibility},
                result_backend_transport_options={'visibility_timeout':visibility})

CPYTHON = ROOT / 'CMap/.venv/bin/python'
TPYTHON = ROOT / 'CTransformer/.venv/bin/python'
SPYTHON = ROOT / 'CShaper/.venv/bin/python'
EPYTHON = ROOT / 'EmbSAM/.venv/bin/python'
# Bundled post-processing tools use Capp's shared scientific environment.
GPYTHON = CAPP / '.venv/bin/python'
VERIFY = CAPP / 'controller/check_science.py'
# If a worker dies mid-command, the child retains the job lock until it exits.
# Redelivery or recovery then cannot race the orphan's writes.
worker_lock_fd = ContextVar('worker_lock_fd')
RANGES = {'metadata':(0,10), 'cmap':(10,80), 'embsam':(10,80), 'ctransformer':(10,70),
          'cshaper':(10,70),
          'gltf':(80,99)}


def stage_range(stage, m):
    if stage == 'gltf' and m.get('method') in ('CTransformer', 'CShaper'):
        return (70, 85)
    return RANGES[stage]


class Cancelled(Exception):
    pass


def publish_progress(job, stage, data):
    keys = ('stage','percent','files_done','files_total','pages_done','pages_total',
            'planes_done','planes_total','cell_count','meshes_done','meshes_total',
            'pairs_done','pairs_total','cells_done','cells_total')
    detail = {k:data[k] for k in keys if k in data}
    start, end = stage_range(stage, manifest(job))
    change(job, percent=start+(end-start)*data.get('percent', 0)//100,
           stage_progress=detail, **({'cell_count':data['cell_count']} if 'cell_count' in data else {}))


def execute(job, stage, m, argv, result_progress=None, *, validating=False,
            progress_callback=None, lock_fd=None):
    cmd = list(map(str, argv))
    m.setdefault('commands', {}).setdefault(stage, []).append({'at':now(),'argv':cmd})
    save_manifest(job, m)
    if result_progress:
        result_progress.unlink(missing_ok=True)
    if validating:
        change(job, stage_progress={'stage':'validating_artifacts'})
    last = None
    started = time.monotonic()
    try:
        with (job/'logs'/f'{stage}.log').open('a') as log:
            print(f'\n{now()}  {cmd!r}', file=log, flush=True)
            inherited_lock = worker_lock_fd.get() if lock_fd is None else lock_fd
            with subprocess.Popen(cmd, cwd=CAPP, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, pass_fds=(inherited_lock,)) as child:
                try:
                    while True:
                        if snapshot(job)['status'] == 'cancelled':
                            raise Cancelled()
                        if result_progress and result_progress.is_file():
                            data = read_json(result_progress)
                            if data != last:
                                if progress_callback:
                                    progress_callback(data)
                                else:
                                    publish_progress(job, stage, data)
                                last = data
                        if child.poll() is not None:
                            break
                        try:
                            child.wait(timeout=.15)
                        except subprocess.TimeoutExpired:
                            pass
                    if child.returncode:
                        log.flush()
                        with (job/'logs'/f'{stage}.log').open('rb') as reader:
                            reader.seek(max(0, reader.seek(0,2)-4096))
                            lines = reader.read().decode(errors='replace').strip().splitlines()
                        reason = (last or {}).get('error') or (lines[-1] if lines else 'no diagnostic')
                        raise ValueError(f'{stage} command exited {child.returncode}: {reason}')
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
        audit.function(job, cmd[1] if len(cmd) > 1 else cmd[0], details={
            'stage': stage, 'argv': cmd, 'elapsed_seconds': round(time.monotonic() - started, 3),
            'validation_only': validating,
        })
    except Exception as error:
        audit.function(job, cmd[1] if len(cmd) > 1 else cmd[0], status='failed', details={
            'stage': stage, 'argv': cmd, 'elapsed_seconds': round(time.monotonic() - started, 3),
            'validation_only': validating, 'error': str(error),
        })
        raise


def verify(job, stage, m, folder=None, *, lock_fd=None):
    out = job / 'metadata' / f'{stage}_validation.json'
    python = (GPYTHON if stage in ('gltf', 'contacts') else
              EPYTHON if stage == 'embsam' else
              SPYTHON if stage == 'cshaper' else
              TPYTHON if m.get('method') == 'CTransformer' else CPYTHON)
    args = [python, VERIFY, stage, job, out]
    if folder:
        args.extend(['--folder', folder])
    execute(job, stage, m, args, validating=True, lock_fd=lock_fd)
    return read_json(out)


def metadata(job, m):
    report = job / ARTIFACTS['tiff_report']
    with tempfile.TemporaryDirectory(dir=report.parent) as tmp:
        staged = Path(tmp) / 'tiff_planes.csv'
        execute(job, 'metadata', m, [CPYTHON,CAPP/'tiff_zip_to_csv.py',job/'input/membrane.zip',
                staged,'--progress-file',job/'progress/metadata.json'],job/'progress/metadata.json')
        staged.replace(report)
    m.update(verify(job, 'metadata', m))
    m['report_sha256'] = checksum(report)
    resolved, sources, required = resolve_spacing(m)
    if required:
        save_manifest(job, m)
        change(job, status='waiting_for_input', percent=10, required_input=required,
               sample=m['sample'], timepoint=m['timepoint'], plane_count=m['plane_count'],
               source_shape=m['source_shape'], measured=m['measured'],
               calibration_blocked=bool(m.get('anisotropic')))
        return None
    m.update(resolved)
    m['spacing_sources'] = sources
    save_manifest(job, m)
    change(job, sample=m['sample'], timepoint=m['timepoint'], source_shape=m['source_shape'],
           plane_count=m['plane_count'], xy_spacing_um=m['xy_spacing_um'], z_spacing_um=m['z_spacing_um'],
           measured=m['measured'], spacing_sources=sources, required_input={})
    audit.update(job, parameters={
        'sample': m['sample'], 'timepoint': m['timepoint'],
        'source_shape': m['source_shape'], 'requested_spacing': m['requested_spacing'],
        'spacing_from_metadata': m['spacing_from_metadata'],
        'resolved_spacing_um': [m['xy_spacing_um'], m['z_spacing_um']],
        'spacing_sources': sources,
        **({'embsam_data_shape': m.get('embsam_data_shape'),
            'embsam_device': m.get('embsam_device', 'auto')} if m.get('method') == 'EmbSAM' else {}),
    })
    return {'CTransformer': 'ctransformer', 'CShaper': 'cshaper', 'EmbSAM': 'embsam'}.get(m.get('method'), 'cmap')


def segment(job, m):
    path = job / ARTIFACTS['nifti']
    cached = m.get('nifti', {})
    if not (path.is_file() and cached.get('sha256') == checksum(path)):
        progress = job/'progress/cmap.json'
        execute(job, 'cmap', m, [CPYTHON,CAPP/'run_cmap.py',job/'input/membrane.zip',job/'input/tracing.csv',
                path,'--timepoint',m['timepoint'],'--spacing-um',m['xy_spacing_um'],m['z_spacing_um'],
                '--tiff-metadata-csv', job/ARTIFACTS['tiff_report'],
                '--progress-file',progress], progress)
    checked = verify(job, 'cmap', m)
    m['nifti'] = dict(**checked, sha256=checksum(path), path=ARTIFACTS['nifti'])
    save_manifest(job, m)
    change(job, cell_count=checked['cell_count'], output_shape=checked['shape'])
    return 'gltf'


def segment_embsam(job, m):
    path = job / ARTIFACTS['nifti']
    data_shape = m.get('embsam_data_shape')
    if not data_shape:
        source = m['source_shape']
        data_shape = [source[0] // 2, source[1] // 2,
                      max(1, round(source[2] * m['z_spacing_um'] / (2 * m['xy_spacing_um'])))]
        m['embsam_data_shape'] = data_shape
    audit.update(job, parameters={
        **audit.read_json(job / audit.SUMMARY).get('parameters', {}),
        'embsam_data_shape': data_shape,
        'embsam_device': m.get('embsam_device', 'auto'),
    })
    output_embsam = job / 'output/EmbSAM'
    cells = job / 'output/cells.json'
    geometry = job / 'output/geometry.json'
    valid = (path.is_file() and m.get('nifti', {}).get('sha256') == checksum(path)
             and cells.is_file() and geometry.is_file())
    if not valid:
        progress = job / 'progress/embsam.json'
        rootname = re.sub(r'[^A-Za-z0-9_.-]+', '_', m['sample']).strip('._') or 'sample'
        rootname += '_'
        try:
            execute(job, 'embsam', m, [
                CPYTHON, CAPP / 'run_embsam.py', job / 'input/membrane.zip', job / 'input/tracing.csv', path,
                '--output-embsam', output_embsam, '--cells-json', cells, '--geometry-json', geometry,
                '--work-dir', job / 'intermediate/embsam', '--progress-file', progress,
                '--log', job / 'logs/embsam.log', '--embsam', ROOT / 'EmbSAM', '--python', EPYTHON,
                '--rootname', rootname, '--timepoint', m['timepoint'], '--source-shape', *m['source_shape'],
                '--spacing-um', m['xy_spacing_um'], m['xy_spacing_um'], m['z_spacing_um'],
                '--data-shape', ','.join(str(value) for value in data_shape), '--device', m.get('embsam_device', 'auto'),
            ], progress)
        except Exception:
            record = job / 'intermediate/embsam/embsam_execution.json'
            if record.is_file():
                details = read_json(record)
                audit.update(job, parameters={
                    **audit.read_json(job / audit.SUMMARY).get('parameters', {}),
                    'embsam_runtime': details.get('parameters', {}),
                })
                if details.get('result'):
                    audit.record_result(job, details['result'])
                for function in details.get('functions', []):
                    audit.function(job, function['name'], status=function['status'], details=function)
            raise
        record = job / 'intermediate/embsam/embsam_execution.json'
        if record.is_file():
            details = read_json(record)
            audit.update(job, parameters={
                **audit.read_json(job / audit.SUMMARY).get('parameters', {}),
                'embsam_runtime': details.get('parameters', {}),
            })
            if details.get('result'):
                audit.record_result(job, details['result'])
            for function in details.get('functions', []):
                audit.function(job, function['name'], status=function['status'], details=function)
    checked = verify(job, 'embsam', m)
    m['nifti'] = dict(**checked, sha256=checksum(path), path=ARTIFACTS['nifti'])
    m['embsam'] = {
        'data_shape': data_shape, 'device': m.get('embsam_device', 'auto'),
        'cells': 'output/cells.json', 'geometry': 'output/geometry.json',
    }
    save_manifest(job, m)
    change(job, cell_count=checked['cell_count'], output_shape=checked['shape'])
    return 'gltf'


def segment_ctransformer(job, m):
    path = job / ARTIFACTS['nifti']
    cached = m.get('nifti', {})
    membrane = job / 'output/segMemb.nii.gz'
    timepoint = m['timepoint']
    raw_membrane = (job/'intermediate/ctransformer'/f'timepoint_{timepoint:03d}'/'dataset'
                    /EMBRYO/'RawMemb'/f'{EMBRYO}_{timepoint:03d}_rawMemb.nii.gz')
    if not (path.is_file() and cached.get('sha256') == checksum(path)
            and membrane.is_file() and cached.get('membrane_sha256') == checksum(membrane)
            and raw_membrane.is_file()):
        progress = job / 'progress/ctransformer.json'
        execute(job, 'ctransformer', m, [TPYTHON, CAPP/'run_ctransformer.py', job/'input/membrane.zip',
                path, '--timepoint', m['timepoint'], '--spacing-um', m['xy_spacing_um'], m['z_spacing_um'],
                '--metadata-csv', job/ARTIFACTS['tiff_report'], '--work-dir', job/'intermediate/ctransformer',
                '--membrane-output', membrane, '--progress-file', progress], progress)
    checked = verify(job, 'ctransformer', m)
    m['nifti'] = dict(**checked, sha256=checksum(path), path=ARTIFACTS['nifti'],
                      membrane_sha256=checksum(membrane))
    if cached.get('sha256') != m['nifti']['sha256']:
        m.pop('contact_cache', None)
        m.pop('contact_artifacts', None)
    m['raw_membrane'] = {
        'path': str(raw_membrane.relative_to(job)),
        'sha256': checksum(raw_membrane),
    }
    m['model'] = dict(network='MDFNetBin', checkpoint=str(ROOT/'CTransformer/ckpts/CTransformer_model_epoch_50.pth'),
                      checkpoint_sha256=checksum(ROOT/'CTransformer/ckpts/CTransformer_model_epoch_50.pth'))
    save_manifest(job, m)
    change(job, cell_count=checked['cell_count'], output_shape=checked['shape'])
    return 'gltf'


def segment_cshaper(job, m):
    path = job / ARTIFACTS['nifti']
    membrane = job / 'output/segMemb.nii.gz'
    cached = m.get('nifti', {})
    if not (path.is_file() and cached.get('sha256') == checksum(path)
            and membrane.is_file() and cached.get('membrane_sha256') == checksum(membrane)):
        progress = job / 'progress/cshaper.json'
        execute(job, 'cshaper', m, [SPYTHON, CAPP/'run_cshaper.py', job/'input/membrane.zip',
                path, '--timepoint', m['timepoint'], '--spacing-um', m['xy_spacing_um'], m['z_spacing_um'],
                '--work-dir', job/'intermediate/cshaper',
                '--membrane-output', membrane, '--progress-file', progress], progress)
    checked = verify(job, 'cshaper', m)
    m['nifti'] = dict(**checked, sha256=checksum(path), path=ARTIFACTS['nifti'],
                      membrane_sha256=checksum(membrane))
    if cached.get('sha256') != m['nifti']['sha256']:
        m.pop('contact_cache', None)
        m.pop('contact_artifacts', None)
    checkpoint = ROOT/'CShaper/ModelCell/CShaper_50000.ckpt.index'
    m['model'] = dict(network='CShaper', checkpoint=str(checkpoint.with_suffix('')),
                      checkpoint_sha256=checksum(checkpoint),
                      checkpoint_data_sha256=checksum(ROOT/'CShaper/ModelCell/CShaper_50000.ckpt.data-00000-of-00001'))
    save_manifest(job, m)
    change(job, cell_count=checked['cell_count'], output_shape=checked['shape'])
    return 'gltf'


def export(job, m):
    nifti = job / ARTIFACTS['nifti']
    if checksum(nifti) != m['nifti']['sha256']:
        raise ValueError('Validated NIfTI checksum changed before export')
    if checksum(job / ARTIFACTS['tiff_report']) != m['report_sha256']:
        raise ValueError('Validated TIFF report checksum changed before export')
    dest = job / 'output/gltf'
    cached = m.get('gltf_artifacts', m.get('artifacts', {}))
    reuse = all((job/path).is_file() and cached.get(name,{}).get('sha256') == checksum(job/path)
                for name,path in ARTIFACTS.items())
    if reuse:
        checked = verify(job, 'gltf', m, dest)
    else:
        progress = job/'progress/gltf.json'
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp)/'gltf'
            execute(job, 'gltf', m, [GPYTHON,CAPP/'tools/nii2gltf/export_labels.py',nifti,staged,
                    '--sample',m['sample'],'--timepoint',m['timepoint'],'--method',m.get('method', 'CMap'),
                    '--source-shape',*m['source_shape'],'--source-voxel-size-um',
                    m['xy_spacing_um'],m['xy_spacing_um'],m['z_spacing_um'],'--progress-file',progress], progress)
            checked = verify(job, 'gltf', m, staged)
            # A previous interrupted publish can be safely replaced. Downloads
            # are exposed only after all three verified files are committed.
            dest.mkdir(exist_ok=True)
            for artifact in ('gltf','locations','model_info'):
                target = job/ARTIFACTS[artifact]
                (staged / target.name).replace(target)
    m['gltf_artifacts'] = {name:{'path':path,'sha256':checksum(job/path)} for name,path in ARTIFACTS.items()}
    complete(job, m, checked)


def complete(job, m, checked, *, allow_terminal=False):
    artifacts = artifacts_for(m)
    m['artifacts'] = {name:{'path':path,'sha256':checksum(job/path)} for name,path in artifacts.items()}
    save_manifest(job,m)
    audit.record_outputs(job, artifacts)
    if m.get('method') == 'EmbSAM':
        execution = job / 'intermediate/embsam/embsam_execution.json'
        extras = {}
        if execution.is_file():
            extras['embsam_execution'] = 'intermediate/embsam/embsam_execution.json'
        result_record = read_json(execution) if execution.is_file() else {}
        for index, output in enumerate(result_record.get('outputs', []), start=1):
            output_path = Path(output.get('path', ''))
            if output_path.is_file() and output_path.is_relative_to(job):
                extras[f'embsam_output_{index:03d}'] = str(output_path.relative_to(job))
        if extras:
            audit.record_outputs(job, extras)
    audit.record_result(job, {
        'pipeline': m.get('method', 'CMap'),
        'cell_count': m.get('nifti', {}).get('cell_count', checked.get('cell_count')),
        'mesh_count': checked.get('mesh_count'),
        'output_shape': m.get('nifti', {}).get('shape', checked.get('shape')),
        'timepoint': m.get('timepoint'),
        'resolved_spacing_um': [m.get('xy_spacing_um'), m.get('xy_spacing_um'), m.get('z_spacing_um')],
        'spacing_sources': m.get('spacing_sources'),
        **({'model': m['model']} if m.get('model') else {}),
    })
    audit.finish(job, 'completed')
    change(job, allow_terminal=allow_terminal, status='completed', percent=100,
           stage_progress={'stage':'done',**checked},
           output_paths=artifacts, error=None, **checked)


def finalize_legacy_contact_stage(job, m, *, allow_terminal=False):
    """Finish a pre-refactor job at its already-validated glTF, without contacts."""
    try:
        checked = read_json(job/'metadata/gltf_validation.json')
        cached = m.get('gltf_artifacts', {})
        if (set(cached) != set(ARTIFACTS)
                or any(not (job/path).is_file()
                       or checksum(job/path) != cached[name]['sha256']
                       for name, path in ARTIFACTS.items())
                or checked.get('mesh_count') != m['nifti']['cell_count']):
            return False
        complete(job, m, checked, allow_terminal=allow_terminal)
    except (KeyError, OSError, ValueError):
        return False
    return True


def export_contacts(job, m, *, lock_fd=None, progress_callback=None):
    nifti = effective_segmentation(job)
    input_sha256 = checksum(nifti)
    corrected = nifti.name == 'segCell.Cor.nii.gz'
    if checksum(job/'output/segMemb.nii.gz') != m['nifti']['membrane_sha256']:
        raise ValueError('Validated membrane prediction checksum changed before contact export')
    if checksum(job/ARTIFACTS['tiff_report']) != m['report_sha256']:
        raise ValueError('Validated TIFF report checksum changed before contact export')
    if not corrected and any(checksum(job/value['path']) != value['sha256'] for value in m['gltf_artifacts'].values()):
        raise ValueError('Validated cell artifacts changed before contact export')
    cache = job/'output/contact_voxel_cache.npz'
    saved_cache = m.get('contact_cache', {})
    cache_sha256 = saved_cache.get('sha256') if saved_cache.get('input_sha256') == input_sha256 else None
    cached = m.get('contact_artifacts', {})
    reuse = (cache.is_file() and cache_sha256 == checksum(cache)
             and all((job/path).is_file() and cached.get(name, {}).get('sha256') == checksum(job/path)
                     for name, path in CONTACT_ARTIFACTS.items()))
    dest = job / 'output/contacts'
    if not reuse:
        progress = job / 'progress/contacts.json'
        source_spacing = [m['xy_spacing_um'], m['xy_spacing_um'], m['z_spacing_um']]
        spacing = [n*s/g for n,s,g in zip(m['source_shape'], source_spacing, m['nifti']['shape'])]
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / 'contacts'
            command = [GPYTHON, CAPP/'tools/nii2Con/run_contacts.py', nifti, staged,
                       '--spacing-um', *spacing, '--contact-cache', cache, '--progress-file', progress]
            if cache_sha256:
                command.extend(['--cache-sha256', cache_sha256])
            try:
                execute(job, 'contacts', m, command, progress,
                        progress_callback=progress_callback, lock_fd=lock_fd)
            finally:
                # Retain a finished cache even if mesh export failed, so retries can reuse it.
                details = read_json(progress) if progress.is_file() else {}
                if details.get('cache_sha256'):
                    m['contact_cache'] = {'path': str(cache.relative_to(job)),
                                          'sha256': details['cache_sha256'],
                                          'input_path': str(nifti.relative_to(job)),
                                          'input_sha256': input_sha256}
                    save_manifest(job, m)
            checked = verify(job, 'contacts', m, staged, lock_fd=lock_fd)
            with ZipFile(staged/'pair_masks.zip', 'w', compression=ZIP_DEFLATED) as archive:
                for mask in sorted((staged/'pair_masks').glob('*.nii.gz')):
                    archive.write(mask, arcname='pair_masks/'+mask.name)
            # Publish a complete directory while the job remains unavailable for download.
            if dest.exists():
                dest.rename(Path(tmp) / 'previous_contacts')
            staged.rename(dest)
    checked = verify(job, 'contacts', m, dest, lock_fd=lock_fd)
    m['contact_artifacts'] = {
        name: {'path': path, 'sha256': checksum(job/path)}
        for name, path in CONTACT_ARTIFACTS.items()
    }
    save_manifest(job, m)
    return dict(mesh_count=checked.get('cell_count', m['nifti']['cell_count']), **checked,
                artifacts={name: entry['path'] for name, entry in m['contact_artifacts'].items()},
                artifact_sha256={name: entry['sha256']
                                 for name, entry in m['contact_artifacts'].items()})


def enqueue(job, stage):
    {'metadata':inspect_upload, 'cmap':run_cmap, 'embsam':run_embsam, 'ctransformer':run_ctransformer,
     'cshaper':run_cshaper,
     'gltf':export_gltf}[stage].delay(job.name)


def work(job_id, stage, action):
    job = job_dir(job_id)
    if not job.is_dir():
        return
    with lock(job, 'worker') as handle:
        worker_lock_fd.set(handle.fileno())
        state = read_json(job/'metadata/status.json')
        if state['status'] not in ('queued','running') or state['stage'] != stage:
            return
        if not change(job, only_status={'queued','running'}, status='running', stage=stage,
                      percent=stage_range(stage, manifest(job))[0], stage_progress={'stage':'starting'}, error=None):
            return
        try:
            m = manifest(job)
            details = {'method': m.get('method', 'CMap')}
            if stage == 'embsam':
                details.update(data_shape=m.get('embsam_data_shape'), device=m.get('embsam_device', 'auto'),
                               checkpoint_directory='EmbSAM/model_parameters')
            audit.update(job, status='running')
            audit.stage(job, stage, 'running', details=details)
            for name, expected in m['input_checksums'].items():
                if checksum(job/'input'/name) != expected:
                    raise ValueError(f'Input checksum changed: {name}')
            next_stage = action(job,m)
            if next_stage and change(job, only_status={'running'}, status='queued', stage=next_stage,
                                     percent=stage_range(next_stage, m)[0], stage_progress={}):
                audit.stage(job, stage, 'completed')
                enqueue(job,next_stage)
            elif not next_stage:
                current = snapshot(job)
                if current['status'] == 'waiting_for_input':
                    audit.stage(job, stage, 'waiting_for_input', details=current.get('required_input'))
                    audit.update(job, status='waiting_for_input')
                else:
                    audit.stage(job, stage, 'completed')
        except Cancelled:
            audit.stage(job, stage, 'cancelled')
            audit.finish(job, 'cancelled')
            return
        except RedisError:
            raise
        except Exception as exc:
            with (job/'logs'/f'{stage}.log').open('a') as log:
                print(f'{now()} {type(exc).__name__}: {exc}',file=log)
            change(job,status='failed',error=str(exc)[:1500])
            audit.stage(job, stage, 'failed', details={'log': f'logs/{stage}.log'}, error=str(exc)[:1500])
            audit.record_outputs(job, {
                name: relative for name, relative in artifacts_for(manifest(job)).items()
                if (job / relative).is_file()
            })
            if stage == 'embsam':
                execution = job / 'intermediate/embsam/embsam_execution.json'
                if execution.is_file():
                    audit.record_outputs(job, {'embsam_execution': 'intermediate/embsam/embsam_execution.json'})
            audit.finish(job, 'failed', error=str(exc)[:1500])


@app.task(name='capp.inspect_upload', autoretry_for=(RedisError,), retry_backoff=True)
def inspect_upload(job_id):
    work(job_id,'metadata',metadata)


@app.task(name='capp.run_cmap', autoretry_for=(RedisError,), retry_backoff=True)
def run_cmap(job_id):
    work(job_id,'cmap',segment)


@app.task(name='capp.run_embsam', autoretry_for=(RedisError,), retry_backoff=True)
def run_embsam(job_id):
    work(job_id, 'embsam', segment_embsam)


@app.task(name='capp.run_ctransformer', autoretry_for=(RedisError,), retry_backoff=True)
def run_ctransformer(job_id):
    work(job_id, 'ctransformer', segment_ctransformer)


@app.task(name='capp.run_cshaper', autoretry_for=(RedisError,), retry_backoff=True)
def run_cshaper(job_id):
    work(job_id, 'cshaper', segment_cshaper)


@app.task(name='capp.export_gltf', autoretry_for=(RedisError,), retry_backoff=True)
def export_gltf(job_id):
    work(job_id,'gltf',export)


@app.task(name='capp.export_contacts', autoretry_for=(RedisError,), retry_backoff=True)
def export_contact_voxels(job_id):
    perform_contact_export(job_dir(job_id))


@app.task(name='capp.export_cmap_contacts', autoretry_for=(RedisError,), retry_backoff=True)
def export_cmap_contacts(job_id):
    perform_cmap_contact_export(job_dir(job_id))


@app.task(name='capp.shape_descriptors')
def run_shape_descriptors(job_id):
    measure_shapes(job_dir(job_id))


@app.task(name='capp.nuclei')
def run_nuclei(job_id):
    generate_nuclei(job_dir(job_id))
