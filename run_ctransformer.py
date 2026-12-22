#!/usr/bin/env python3
"""Run the locally installed CTransformer on one ZIP of membrane TIFF planes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent.parent
CTRANSFORMER = ROOT / 'CTransformer'
PYTHON = CTRANSFORMER / '.venv/bin/python'
CHECKPOINT = CTRANSFORMER / 'ckpts/CTransformer_model_epoch_50.pth'

if __name__ == '__main__' and Path(sys.prefix) != CTRANSFORMER / '.venv':
    if not PYTHON.is_file():
        sys.exit(f'Missing CTransformer interpreter: {PYTHON}')
    os.execv(str(PYTHON), [str(PYTHON), __file__, *sys.argv[1:]])

import nibabel as nib
import numpy as np
import yaml

from controller.files import StageProgress, checksum
from model_grid import model_input_shape
from tiff_stack import EMBRYO, select_stack, stage_stack
from tiff_zip_to_csv import report


def save_volume(data, affine, metadata, path):
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units('micron')
    image.header.extensions.append(nib.nifti1.Nifti1Extension(6, json.dumps(metadata).encode()))
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / 'volume.nii.gz'
        nib.save(image, staged)
        os.replace(staged, path)


def run_ctransformer(args, progress):
    xy, dz = args.spacing_um
    if not np.isfinite([xy, dz]).all() or min(xy, dz) <= 0:
        raise ValueError('--spacing-um XY Z requires positive finite micrometer values')
    output = args.output.expanduser().resolve()
    membrane = (args.membrane_output or output.parent / 'segMemb.nii.gz').expanduser().resolve()
    contact_cache = args.contact_cache.expanduser().resolve() if args.contact_cache else None
    work = (args.work_dir or output.parent / 'ctransformer').expanduser().resolve()
    csv_path = (args.metadata_csv or output.parent / 'metadata/tiff_planes.csv').expanduser().resolve()
    paths = [output, membrane, csv_path, Path(progress.path).resolve()]
    if contact_cache:
        paths.append(contact_cache)
    if len(set(paths)) != len(paths) or args.zip.resolve() in paths:
        raise ValueError('Inputs, outputs, metadata CSV and progress require separate paths')
    if not all(path.name.endswith('.nii.gz') for path in (output, membrane)):
        raise ValueError('Cell and membrane outputs must end in .nii.gz')
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f'Missing checkpoint: {CHECKPOINT}')
    output.parent.mkdir(parents=True, exist_ok=True)
    membrane.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    progress.update(stage='inspecting_tiffs', percent=0)
    report(args.zip, csv_path)

    # The local preprocessing function has the same percentile scaling,
    # interpolation and reversed Z order used in earlier CTransformer runs.
    sys.path.insert(0, str(CTRANSFORMER))
    from preprocess_script import stack_memb_slices
    with tempfile.TemporaryDirectory(prefix='tiffs-', dir=work) as tmp:
        tiffs = Path(tmp) / 'planes'
        with ZipFile(args.zip) as archive:
            timepoint, entries = select_stack(archive, None, args.timepoint)
            progress.update(stage='reading_tiffs', percent=1, timepoint=timepoint)
            source = stage_stack(archive, entries, tiffs, timepoint, progress)
        height, width, depth = source
        grid = (height // 2, width // 2, int(depth * dz / (2 * xy)))
        if min(grid) < 8:
            raise ValueError(f'CTransformer watershed needs a larger derived grid than {grid}')
        voxel_um = np.asarray(source) * [xy, xy, dz] / grid
        model_grid = model_input_shape(grid)
        dataset = work / f'timepoint_{timepoint:03d}' / 'dataset'
        raw_dir = dataset / EMBRYO / 'RawMemb'
        progress.update(stage='preparing_volumes', percent=10)
        stack_memb_slices((str(tiffs), str(raw_dir), EMBRYO, timepoint, grid, depth, voxel_um))

    # Isolate each invocation so a retry can never pick up old predictions.
    with tempfile.TemporaryDirectory(prefix='prediction-', dir=work) as tmp:
        prediction = Path(tmp)
        cfg = dict(
            workflow_step='3_RUN', net='MDFNetBin',
            net_params=dict(in_channels=1, n_first=32, conv_channels=64, groups=16,
                            norm='in', out_class=1),
            is_input_nuc_channel=False, running_embryo_names=[EMBRYO],
            dataset_name='NiigzRunDataset', trained_model=str(CHECKPOINT), seed=1024,
            run_data_path=str(dataset), output_data_path=str(prediction),
            run_transforms=f'Compose([Resize({model_grid}), NumpyType((np.float32,))])',
            is_predict_memb=True, is_segment_cell=True, is_nuc_labelled=False,
            is_nuc_predicted=False, mem_edt_threshold=9, is_4D=False)
        config = work / 'ctransformer.yaml'
        config.write_text(yaml.safe_dump(cfg))
        prefix = f'{EMBRYO}_{timepoint:03d}'
        predicted_membrane = prediction / EMBRYO / 'SegMemb' / f'{prefix}_segMemb.nii.gz'
        predicted_cells = prediction / EMBRYO / 'SegCell' / f'{prefix}_segCell.nii.gz'
        progress.update(stage='predicting_membranes', percent=20)
        command = [str(PYTHON), '-u', str(CTRANSFORMER / '3_run_segmentation.py'),
                   '--cfg', str(config), '--gpu', '0']
        print(f'Running CTransformer MDFNetBin, timepoint {timepoint}, source {source}, '
              f'physical grid {grid}, model input {model_grid}', flush=True)
        with subprocess.Popen(command, cwd=work) as child:
            try:
                while child.poll() is None:
                    if predicted_membrane.is_file() and progress.state['stage'] != 'segmenting_cells':
                        progress.update(stage='segmenting_cells', percent=60)
                    try:
                        child.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, command)
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
                raise
        progress.update(stage='validating_labels', percent=90)
        labels = np.asanyarray(nib.load(predicted_cells).dataobj)
        distance_map = np.asanyarray(nib.load(predicted_membrane).dataobj)
        if (labels.shape != grid or labels.dtype.kind not in 'ui' or np.any(labels < 0)
                or not np.any(labels > 0) or distance_map.shape != grid
                or not np.isfinite(distance_map).all()):
            raise ValueError('CTransformer returned invalid labels, membrane values or grid dimensions')
        sy, sx, sz = voxel_um
        affine = np.array([[0, sx, 0, (sx-xy)/2], [sy, 0, 0, (sy-xy)/2],
                           [0, 0, -sz, (depth-.5)*dz-sz/2], [0, 0, 0, 1]])
        metadata = dict(method='CTransformer', network='MDFNetBin', checkpoint=str(CHECKPOINT),
                        checkpointSha256=checksum(CHECKPOINT), timepoint=timepoint,
                        sourceShape=list(source), sourceSpacingUm=[xy, xy, dz])
        progress.update(stage='writing_output', percent=95,
                        cell_count=int(np.count_nonzero(np.unique(labels))))
        save_volume(distance_map, affine, metadata, membrane)
        save_volume(labels, affine, metadata, output)
    if contact_cache:
        from contact_measurement import build_and_write_contact_cache

        progress.update(stage='precomputing_contacts', percent=0, cells_done=0)
        pairs, _, _, _ = build_and_write_contact_cache(labels, output, contact_cache, progress)
        print(f'Saved {len(pairs)} contact masks to {contact_cache}', flush=True)
    print(f'Wrote CTransformer cell labels to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path, help='ZIP of grayscale membrane TIFFs')
    parser.add_argument('output', type=Path, help='Destination cell-label .nii.gz')
    parser.add_argument('--spacing-um', type=float, nargs=2, required=True, metavar=('XY', 'Z'),
                        help='Source XY pixel size and Z spacing in micrometers')
    parser.add_argument('--timepoint', type=int, help='Required for multiple or unnamed timepoints')
    parser.add_argument('--membrane-output', type=Path, help='Defaults to OUTPUT_DIR/segMemb.nii.gz')
    parser.add_argument('--contact-cache', type=Path, metavar='PATH',
                        help='Also compute contact masks and save them to PATH (off by default)')
    parser.add_argument('--metadata-csv', type=Path, help='Defaults to OUTPUT_DIR/metadata/tiff_planes.csv')
    parser.add_argument('--work-dir', type=Path, help='Retained raw NIfTI and configuration directory')
    parser.add_argument('--progress-file', type=Path, help='Defaults to OUTPUT.progress.json')
    args = parser.parse_args()
    path = args.progress_file or Path(str(args.output) + '.progress.json')
    membrane = args.membrane_output or args.output.parent/'segMemb.nii.gz'
    csv_path = args.metadata_csv or args.output.parent/'metadata/tiff_planes.csv'
    reserved = [args.zip, args.output, membrane, csv_path]
    if args.contact_cache:
        reserved.append(args.contact_cache)
    if path.resolve() in {file.expanduser().resolve() for file in reserved}:
        parser.error('Progress requires a path separate from inputs, outputs, cache and metadata CSV')
    progress = StageProgress(path)
    try:
        run_ctransformer(args, progress)
        progress.update(status='completed', stage='done', percent=100)
    except (Exception, KeyboardInterrupt) as exc:
        progress.update(status='failed', error=str(exc) or type(exc).__name__)
        parser.exit(130 if isinstance(exc, KeyboardInterrupt) else 1,
                    f'CTransformer pipeline failed: {exc}\n')


if __name__ == '__main__':
    main()
