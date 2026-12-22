#!/usr/bin/env python3
"""Run the local CShaper model on one membrane TIFF stack."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
CSHAPER = ROOT / 'CShaper'
PYTHON = CSHAPER / '.venv/bin/python'
CHECKPOINT = CSHAPER / 'ModelCell/CShaper_50000.ckpt'
CHECKPOINT_INDEX = Path(str(CHECKPOINT) + '.index')
CHECKPOINT_DATA = Path(str(CHECKPOINT) + '.data-00000-of-00001')
CAPP = Path(__file__).resolve().parent
sys.path.insert(0, str(CAPP))

if __name__ == '__main__' and Path(sys.prefix) != CSHAPER / '.venv':
    if not PYTHON.is_file():
        sys.exit(f'Missing CShaper interpreter: {PYTHON}')
    os.execv(str(PYTHON), [str(PYTHON), __file__, *sys.argv[1:]])

import nibabel as nib
import numpy as np
from PIL import Image
from skimage.exposure import rescale_intensity
from skimage.transform import resize

from controller.files import StageProgress, checksum
from tiff_stack import EMBRYO, select_stack, stage_stack


def write_volume(data, affine, metadata, output):
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units('micron')
    image.header.extensions.append(
        nib.nifti1.Nifti1Extension(6, json.dumps(metadata).encode('utf-8'))
    )
    nib.save(image, output)


def prepare_model_input(plane_folder, source_shape, timepoint, grid, raw_folder, affine, progress):
    _, _, depth = source_shape
    planes = []
    for plane in range(1, depth + 1):
        name = f'{EMBRYO}_L1-t{timepoint:03d}-p{plane:02d}.tif'
        with Image.open(plane_folder / name) as image:
            planes.insert(0, np.asarray(image))
    volume = np.transpose(np.stack(planes), (1, 2, 0))
    low, high = np.percentile(volume, (0.2, 99.9))
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError('The TIFF stack has no usable membrane intensity range')
    volume = rescale_intensity(volume, in_range=(low, high), out_range=(0, 255.0))
    volume = resize(volume, output_shape=grid, preserve_range=True, order=1).astype(np.uint8)
    output = raw_folder / f'{EMBRYO}_{timepoint:03d}_rawMemb.nii.gz'
    nib.save(nib.Nifti1Image(volume, affine), output)
    progress.update(stage='preparing_model_input', percent=12, output_shape=list(grid))
    return output


def write_config(path, dataset, binary_output, cell_output, checkpoint):
    contents = f"""[data]
data_root = {dataset}
data_names = [{EMBRYO}]
max_time = 1
save_folder = {binary_output}
with_ground_truth = False
label_edt_transform = True
valid_edt_width = 30
label_edt_discrete = True
edt_discrete_num = 16

[network]
data_shape = [24, 128, 96, 1]
label_shape = [16, 128, 96, 1]

[testing]
save_binary_seg = True
model_file = {checkpoint}
save_predicted_map = False
slice_direction = sagittal
direction_fusion = True
batch_size = 1
only_post_process = False
post_process = True
nucleus_filter = False
nucleus_as_seed = False

[segdata]
membseg_path = {binary_output}
nucleus_data_root = {dataset}

[result]
postseg_folder = {cell_output}
save_cell_withmemb = True
save_cell_nomemb = False
"""
    path.write_text(contents, encoding='utf-8')


def run(args, progress):
    xy, z_spacing = args.spacing_um
    if not np.isfinite([xy, z_spacing]).all() or min(xy, z_spacing) <= 0:
        raise ValueError('--spacing-um XY Z requires positive finite micrometer values')
    if not CHECKPOINT_INDEX.is_file() or not CHECKPOINT_DATA.is_file():
        raise FileNotFoundError(f'Missing CShaper checkpoint files for {CHECKPOINT}')

    output = args.output.expanduser().resolve()
    membrane_output = (args.membrane_output or output.parent / 'segMemb.nii.gz').expanduser().resolve()
    work = (args.work_dir or output.parent / 'cshaper').expanduser().resolve()
    progress_path = Path(progress.path).resolve()
    reserved = {output, membrane_output, work, progress_path, args.zip.expanduser().resolve()}
    if len(reserved) != 5:
        raise ValueError('Input, cell output, membrane output, work directory and progress file must be separate')
    if not output.name.endswith('.nii.gz') or not membrane_output.name.endswith('.nii.gz'):
        raise ValueError('Cell and membrane outputs must end in .nii.gz')
    output.parent.mkdir(parents=True, exist_ok=True)
    membrane_output.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    timepoint = args.timepoint
    with tempfile.TemporaryDirectory(prefix='cshaper-', dir=work) as temporary:
        staging = Path(temporary)
        dataset = staging / 'dataset'
        raw_folder = dataset / EMBRYO / 'RawMemb'
        raw_folder.mkdir(parents=True)
        binary_output = staging / 'binary'
        cell_output = staging / 'cells'
        checkpoint_prefix = CHECKPOINT.resolve()
        with ZipFile(args.zip) as archive:
            timepoint, entries = select_stack(archive, None, timepoint)
            plane_folder = staging / 'planes'
            source_shape = stage_stack(archive, entries, plane_folder, timepoint, progress)
            height, width, depth = source_shape
            grid = (height // 2, width // 2, int(depth * z_spacing / (2 * xy)))
            if min(grid) < 8:
                raise ValueError(f'CShaper needs a larger derived grid than {grid}')
            sy, sx, sz = np.asarray((height, width, depth), dtype=np.float64) * (xy, xy, z_spacing) / grid
            affine = np.array([[0, sx, 0, (sx - xy) / 2],
                               [sy, 0, 0, (sy - xy) / 2],
                               [0, 0, -sz, (depth - 0.5) * z_spacing - sz / 2],
                               [0, 0, 0, 1]], dtype=np.float64)
            progress.update(stage='reading_tiffs', percent=1, timepoint=timepoint)
            prepare_model_input(
                plane_folder, source_shape, timepoint, grid, raw_folder, affine, progress,
            )

        config = staging / 'cshaper.ini'
        write_config(config, dataset, binary_output, cell_output, checkpoint_prefix)
        sys.path.insert(0, str(CSHAPER))
        from test import test

        started = time.monotonic()
        progress.update(stage='predicting_and_postprocessing', percent=15,
                        model='CShaper', timepoint=timepoint)
        test(str(config), progress_callback=lambda stage, percent: progress.update(
            stage=stage, percent=percent,
        ))
        elapsed = round(time.monotonic() - started, 2)
        cell_candidates = list(cell_output.rglob('*_segCell.nii.gz'))
        membrane_candidates = list(binary_output.rglob('*_segMemb.nii.gz'))
        if len(cell_candidates) != 1 or len(membrane_candidates) != 1:
            raise RuntimeError(f'CShaper did not create one cell and membrane NIfTI. Cells: {[str(path.relative_to(cell_output)) for path in cell_output.rglob("*") if path.is_file()]}; membrane: {[str(path.relative_to(binary_output)) for path in binary_output.rglob("*") if path.is_file()]}')
        cells = np.asanyarray(nib.load(cell_candidates[0]).dataobj)
        membrane = np.asanyarray(nib.load(membrane_candidates[0]).dataobj)
        if (cells.shape != grid or cells.dtype.kind not in 'ui' or not np.any(cells > 0)
                or membrane.shape != grid or not np.isfinite(membrane).all()
                or not set(np.unique(membrane)).issubset({0, 1})):
            raise ValueError('CShaper returned invalid labels, membrane values or grid dimensions')
        checkpoint_sha = checksum(CHECKPOINT_INDEX)
        checkpoint_data_sha = checksum(CHECKPOINT_DATA)
        metadata = dict(method='CShaper', network='CShaper',
                        checkpoint=str(checkpoint_prefix), checkpointSha256=checkpoint_sha,
                        checkpointDataSha256=checkpoint_data_sha, timepoint=timepoint,
                        sourceShape=list(source_shape), sourceSpacingUm=[xy, xy, z_spacing],
                        predictionSeconds=elapsed)
        progress.update(stage='writing_output', percent=94, cell_count=int(len(np.unique(cells)) - 1))
        write_volume(cells, affine, metadata, output)
        write_volume(membrane.astype(np.uint8), affine, metadata, membrane_output)
    print(f'Wrote CShaper cell labels to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path, help='ZIP of grayscale membrane TIFFs')
    parser.add_argument('output', type=Path, help='Destination cell-label .nii.gz')
    parser.add_argument('--spacing-um', type=float, nargs=2, required=True, metavar=('XY', 'Z'),
                        help='Source XY pixel size and Z spacing in micrometers')
    parser.add_argument('--timepoint', type=int, required=True, help='Timepoint to segment')
    parser.add_argument('--membrane-output', type=Path, help='Defaults to OUTPUT_DIR/segMemb.nii.gz')
    parser.add_argument('--work-dir', type=Path, help='Retained model input and configuration directory')
    parser.add_argument('--progress-file', type=Path, help='Defaults to OUTPUT.progress.json')
    args = parser.parse_args()
    progress_path = args.progress_file or Path(str(args.output) + '.progress.json')
    progress = StageProgress(progress_path)
    try:
        run(args, progress)
        progress.update(status='completed', stage='done', percent=100)
    except (Exception, KeyboardInterrupt) as error:
        progress.update(status='failed', error=str(error) or type(error).__name__)
        parser.exit(130 if isinstance(error, KeyboardInterrupt) else 1,
                    f'CShaper pipeline failed: {error}\n')


if __name__ == '__main__':
    main()
