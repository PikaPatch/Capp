#!/usr/bin/env python3
"""Run EmbSAM from a Capp TIFF ZIP and compose its masks for downstream stages."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

from embsam_adapter import compose
from tiff_stack import select_stack


def write_progress(path: Path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(json.dumps(values, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def parse_shape(value: str) -> tuple[int, int, int]:
    parts = tuple(int(part.strip()) for part in value.split(','))
    if len(parts) != 3 or min(parts) <= 0:
        raise ValueError('EmbSAM data shape must be three positive comma-separated integers')
    return parts


class _TraceTimes:
    """Small select_stack-compatible view of tracing CSV timepoints."""

    def __init__(self, times):
        self.time = sorted(times)


def trace_times(path: Path) -> _TraceTimes:
    import csv

    times = set()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = {field.strip() for field in (reader.fieldnames or [])}
        if 'time' not in fields:
            raise ValueError("Tracing CSV must contain a 'time' column")
        for row in reader:
            try:
                times.add(int(float(row['time'])))
            except (TypeError, ValueError) as error:
                raise ValueError('Tracing CSV contains a non-numeric time value') from error
    return _TraceTimes(times)


def stage_selected_tiffs(archive_path: Path, tracing_csv: Path, raw: Path,
                        rootname: str, timepoint: int, source_shape: tuple[int, int, int],
                        progress_file: Path):
    """Normalize an upload to the exact TIFF names EmbSAM's loader expects."""
    raw.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        _, entries = select_stack(archive, trace_times(tracing_csv), timepoint)
        depth = 0
        image_shape = None
        for entry in entries:
            with Image.open(io.BytesIO(archive.read(entry))) as image:
                frames = image.n_frames
                if len(entries) > 1 and frames != 1:
                    raise ValueError('EmbSAM needs numbered single-plane TIFFs or one multipage Z-stack')
                for page in range(frames):
                    image.seek(page)
                    data = np.asarray(image)
                    if data.ndim != 2 or data.dtype.kind not in 'uif' or not np.isfinite(data).all():
                        raise ValueError(f'Expected a finite numeric grayscale TIFF plane in {entry.filename}')
                    if image_shape is None:
                        image_shape = tuple(int(value) for value in data.shape)
                    if tuple(data.shape) != image_shape:
                        raise ValueError(f'TIFF dimensions changed in {entry.filename}')
                    depth += 1
                    image.copy().save(raw / f'{rootname}{timepoint:03d}_p{depth:02d}.tif',
                                      format='TIFF')
                    write_progress(progress_file, status='running', stage='staging_input',
                                   percent=min(10, 2 + depth), planes_done=depth,
                                   planes_total=max(len(entries), 1))
    if image_shape is None or depth < 2:
        raise ValueError('EmbSAM needs a 3D TIFF stack containing at least two planes')
    expected = tuple(source_shape)
    actual = (*image_shape, depth)
    if actual != expected:
        raise ValueError(f'TIFF stack shape {actual} does not match metadata shape {expected}')
    return actual


def run(args):
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    raw = work / 'raw_tiff'
    nii = work / 'nii'
    embsam_output = work / 'embsam_output'
    prefix = f'{args.rootname}{args.timepoint:03d}_'
    data_shape = parse_shape(args.data_shape)
    run_record = args.work_dir.resolve() / 'embsam_execution.json'
    execution = {
        'status': 'running', 'pipeline': 'EmbSAM',
        'parameters': {
            'rootname': args.rootname, 'timepoint': args.timepoint,
            'source_shape': list(args.source_shape), 'data_shape': list(data_shape),
            'spacing_um': list(args.spacing_um), 'device': args.device,
            'model_type': 'vit_b',
            'known_functions': [
                'EmbSAM.denoise_pipeline',
                'EmbSAM.boundary_localization_pipeline',
                'EmbSAM.segment_anything',
                'Capp.embsam_adapter.compose',
            ],
        },
        'functions': [], 'outputs': [],
    }
    started_at = datetime.now(timezone.utc).isoformat()
    run_record.parent.mkdir(parents=True, exist_ok=True)
    stage_record = work / 'embsam_stage_record.json'

    def save_execution():
        temporary = run_record.with_name(f'.{run_record.name}.tmp')
        temporary.write_text(json.dumps(execution, indent=2) + '\n', encoding='utf-8')
        temporary.replace(run_record)

    def record_error(error):
        execution.update(status='failed', error=str(error), completed_at=datetime.now(timezone.utc).isoformat())
        save_execution()

    execution['started_at'] = started_at
    execution['parameters']['input_zip_sha256'] = hashlib.sha256(args.membrane_zip.read_bytes()).hexdigest()
    execution['parameters']['tracing_csv_sha256'] = hashlib.sha256(args.tracing_csv.read_bytes()).hexdigest()
    save_execution()
    write_progress(args.progress_file, status='running', stage='extracting_input', percent=2)
    staging_started = time.monotonic()
    staging_function = {'name': 'Capp.run_embsam.stage_selected_tiffs', 'status': 'running',
                        'started_at': datetime.now(timezone.utc).isoformat()}
    execution['functions'].append(staging_function)
    save_execution()
    try:
        staged_shape = stage_selected_tiffs(
            args.membrane_zip, args.tracing_csv, raw, args.rootname,
            args.timepoint, tuple(args.source_shape), args.progress_file)
    except Exception as error:
        staging_function.update(status='failed', error=str(error),
                                completed_at=datetime.now(timezone.utc).isoformat(),
                                elapsed_seconds=round(time.monotonic() - staging_started, 3))
        save_execution()
        raise
    staging_function.update(status='completed', shape=list(staged_shape),
                            completed_at=datetime.now(timezone.utc).isoformat(),
                            elapsed_seconds=round(time.monotonic() - staging_started, 3))
    save_execution()
    config = work / 'running_capp.txt'
    config.write_text('\n'.join([
        f'rootname={args.rootname}',
        f'CD_file={args.tracing_csv.resolve()}',
        f'time_point=[{args.timepoint}]',
        f'ori_shape={tuple(args.source_shape)}',
        f'raw_path={raw}',
        f'data_shape={tuple(data_shape)}',
        'scale=255.0',
    ]) + '\n', encoding='utf-8')
    execution['parameters']['config_sha256'] = hashlib.sha256(config.read_bytes()).hexdigest()
    execution['parameters']['checkpoint_sha256'] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((args.embsam / 'model_parameters').glob('*.pth'))
        if path.is_file()
    }
    execution['parameters']['staged_shape'] = list(staged_shape)
    save_execution()
    write_progress(args.progress_file, status='running', stage='embsam', percent=5,
                   parameters={'data_shape': list(data_shape), 'device': args.device})
    command = [
        str(args.python), str(args.embsam / 'EmbSAM.py'),
        '--config_file', str(config), '--nii_path', str(nii), '--opdir', str(embsam_output),
        '--stage-record', str(stage_record), '--progress-file', str(args.progress_file),
    ]
    if args.device != 'auto':
        command.extend(['--device', args.device])
    log_path = args.log
    cli_function = {'name': 'EmbSAM.py', 'status': 'running', 'argv': command,
                    'started_at': datetime.now(timezone.utc).isoformat()}
    execution['functions'].append(cli_function)
    save_execution()
    try:
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'EmbSAM command: {command!r}\n')
            process = subprocess.Popen(command, cwd=args.embsam, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, 'PYTORCH_ENABLE_MPS_FALLBACK': '1'})
            return_code = process.wait()
    except Exception as error:
        cli_function.update(status='failed', error=str(error),
                            completed_at=datetime.now(timezone.utc).isoformat())
        record_error(f'Could not launch EmbSAM: {error}')
        raise
    cli_function.update(status='completed' if return_code == 0 else 'failed',
                        return_code=return_code,
                        completed_at=datetime.now(timezone.utc).isoformat())
    if stage_record.is_file():
        stage_state = json.loads(stage_record.read_text(encoding='utf-8'))
        execution['functions'].extend(stage_state.get('functions', []))
        execution['embsam_stage_status'] = stage_state.get('status')
    save_execution()
    if return_code:
        record_error(f'EmbSAM exited with code {return_code}')
        raise RuntimeError(f'EmbSAM exited with code {return_code}')
    source_result = embsam_output / 'result' / f'{args.rootname}{args.timepoint:03d}'
    if not source_result.is_dir():
        raise RuntimeError(f'EmbSAM did not produce {source_result}')
    preserved = args.output_embsam / 'result' / source_result.name
    if preserved.exists():
        shutil.rmtree(preserved)
    preserved.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_result, preserved)
    write_progress(args.progress_file, status='running', stage='composing_segmentation', percent=90,
                   mask_count=len(list(preserved.glob('*.nii.gz'))))
    compose_started = time.monotonic()
    try:
        composed = compose(
            preserved, prefix, args.segmentation, args.cells_json, args.geometry_json,
            tuple(args.source_shape), tuple(args.spacing_um), args.tracing_csv, args.timepoint,
        )
    except Exception as error:
        execution['functions'].append({
            'name': 'Capp.embsam_adapter.compose', 'status': 'failed',
            'elapsed_seconds': round(time.monotonic() - compose_started, 3),
            'error': str(error),
        })
        save_execution()
        raise
    execution['functions'].append({'name': 'Capp.embsam_adapter.compose', 'status': 'completed',
                                   'cell_count': composed['cell_count'], 'shape': composed['shape'],
                                   'overlap_voxel_count': composed['overlap_voxel_count'],
                                   'overlap_rule': composed['geometry']['overlapRule'],
                                   'elapsed_seconds': round(time.monotonic() - compose_started, 3)})
    for output in (args.segmentation, args.cells_json, args.geometry_json):
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        execution['outputs'].append({'path': str(output), 'sha256': digest})
    masks = sorted(preserved.glob(f'{prefix}*.nii.gz'))
    execution['outputs'].extend({
        'path': str(mask), 'sha256': hashlib.sha256(mask.read_bytes()).hexdigest(),
        'cell_name': mask.name[len(prefix):-7],
    } for mask in masks)
    execution['result'] = {
        'cell_count': composed['cell_count'], 'segmentation_shape': composed['shape'],
        'voxel_count_by_label': composed['voxels'], 'mask_count': len(masks),
        'overlap_voxel_count': composed['overlap_voxel_count'],
    }
    execution.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat())
    save_execution()
    write_progress(args.progress_file, status='completed', stage='done', percent=100,
                   mask_count=composed['cell_count'], shape=composed['shape'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('membrane_zip', type=Path)
    parser.add_argument('tracing_csv', type=Path)
    parser.add_argument('segmentation', type=Path)
    parser.add_argument('--output-embsam', type=Path, required=True)
    parser.add_argument('--cells-json', type=Path, required=True)
    parser.add_argument('--geometry-json', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--progress-file', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--embsam', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--rootname', required=True)
    parser.add_argument('--timepoint', type=int, required=True)
    parser.add_argument('--source-shape', type=int, nargs=3, required=True)
    parser.add_argument('--spacing-um', type=float, nargs=3, required=True)
    parser.add_argument('--data-shape', required=True, help='I,J,K output grid for EmbSAM')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        record_path = args.work_dir.resolve() / 'embsam_execution.json'
        if record_path.is_file():
            state = json.loads(record_path.read_text(encoding='utf-8'))
            stage_record = args.work_dir.resolve() / 'embsam_stage_record.json'
            if stage_record.is_file():
                stage_state = json.loads(stage_record.read_text(encoding='utf-8'))
                known = {item.get('name') for item in state.get('functions', [])}
                state.setdefault('functions', []).extend(
                    item for item in stage_state.get('functions', [])
                    if item.get('name') not in known
                )
                state['embsam_stage_status'] = stage_state.get('status')
            for mask in sorted((args.output_embsam / 'result').glob('**/*.nii.gz')):
                if not any(item.get('path') == str(mask) for item in state.get('outputs', [])):
                    state.setdefault('outputs', []).append({
                        'path': str(mask), 'sha256': hashlib.sha256(mask.read_bytes()).hexdigest(),
                    })
            state.update(status='failed', error=str(error),
                         completed_at=datetime.now(timezone.utc).isoformat())
            record_path.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
        write_progress(args.progress_file, status='failed', stage='error', percent=100, error=str(error))
        raise


if __name__ == '__main__':
    main()
