#!/usr/bin/env python3
"""Run local CMap on one membrane TIFF stack and its matching nucleus trace."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile


CMAP = Path(__file__).resolve().parent.parent / 'CMap'
PYTHON = CMAP / '.venv/bin/python'
if __name__ == '__main__' and Path(sys.prefix) != CMAP / '.venv':
    if not PYTHON.is_file():
        sys.exit(f'Missing CMap interpreter: {PYTHON}')
    os.execv(str(PYTHON), [str(PYTHON), __file__, *sys.argv[1:]])

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from tiff_stack import FRAME_NAME, PLANE_NAME, select_stack, stage_stack
from model_grid import model_input_shape

sys.path.insert(0, str(CMAP))
from data.preprocess_utils import stack_memb_slices

# CMap uses one embryo directory internally. The user's original file names
# are never used as extraction paths.
EMBRYO = 'sample'


class ProgressFile:
    def __init__(self, args):
        output = args.output.expanduser().absolute()
        self.path = (args.progress_file or Path(str(output) + '.progress.json')).expanduser().absolute()
        reserved = {output.resolve(), args.zip.resolve(), args.csv.resolve()}
        if args.tiff_metadata_csv:
            reserved.add(args.tiff_metadata_csv.resolve())
        if self.path.resolve() in reserved:
            raise ValueError('Choose a progress file separate from the inputs and output.')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = dict(status='running', stage='validating_inputs', percent=0,
                          output=str(output), pid=os.getpid(), error=None)
        self.update()

    def update(self, **changes):
        self.state.update(changes, updated_at=datetime.now(timezone.utc).isoformat())
        # Readers opening the path always see one complete snapshot.
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                         prefix='.cmap-progress-', delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(self.state, stream, allow_nan=False)
                stream.write('\n')
                stream.close()
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)


def read_trace(path):
    frame = pd.read_csv(path, dtype={'cell': str}, keep_default_na=False, encoding='utf-8-sig')
    missing = {'cell', 'time', 'x', 'y', 'z'} - set(frame.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")
    frame['time'] = pd.to_numeric(frame['time'], errors='raise')
    if not np.isfinite(frame.time).all() or (frame.time % 1 != 0).any():
        raise ValueError('CSV time must contain integer timepoints.')
    frame['cell'] = frame.cell.str.strip()
    return frame


def nucleus_seeds(trace, time, source, grid):
    rows = trace.loc[trace.time == time].copy()
    if rows.cell.eq('').any() or rows.cell.duplicated().any():
        raise ValueError(f'Each nucleus needs a unique nonempty cell name at timepoint {time}.')
    dictionary = pd.read_csv(CMAP / 'dataset/number_dictionary.csv', index_col=0)['0'].to_dict()
    next_label = max(dictionary.values()) + 1
    for name in sorted(set(trace.cell) - dictionary.keys() - {''}):
        if next_label == 10000:  # CMap's watershed background marker
            next_label += 1
        dictionary[name] = next_label
        next_label += 1
    height, width, planes = source
    seeds = np.zeros(grid, dtype=np.uint16)
    used = {}
    for row in rows.itertuples(index=False):
        x, y, z = float(row.x), float(row.y), float(row.z)
        if not (0 <= x < width and 0 <= y < height and 1 <= z <= planes):
            raise ValueError(f'{row.cell}: coordinates {(x, y, z)} outside TIFF stack {source} (Z is one-based).')
        # CMap indexes rows, columns, then reversed Z. Fractional traces stay
        # fractional until they are projected onto the final marker grid.
        point = (int(y * grid[0] / height), int(x * grid[1] / width),
                 min(grid[2] - 1, grid[2] - int(z * grid[2] / planes)))
        label = int(dictionary[row.cell])
        if not 0 < label <= 65535 or label == 10000:
            raise ValueError(f'{row.cell}: label {label} cannot be represented by CMap.')
        if seeds[point]:
            raise ValueError(f'{row.cell} and {used[int(seeds[point])]} map to the same nucleus voxel {point}.')
        seeds[point] = label
        used[label] = row.cell
    return seeds, used


def read_tiff_metadata(path):
    """Read and validate the report produced by tiff_zip_to_csv.py."""
    required = {'FileName', 'Plane', 'XY', 'Z'}
    records = []
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            missing = ', '.join(sorted(required - set(reader.fieldnames or ())))
            raise ValueError(f'TIFF metadata CSV is missing columns: {missing}')
        for row in reader:
            try:
                plane = int(row['Plane'])
            except (TypeError, ValueError):
                raise ValueError('TIFF metadata CSV has an invalid Plane value')
            z_text = (row['Z'] or '').strip()
            try:
                z = float(z_text) if z_text else None
            except ValueError:
                raise ValueError('TIFF metadata CSV has an invalid Z value')
            xy_text = (row['XY'] or '').strip()
            if ' x ' in xy_text and '?' not in xy_text:
                raise ValueError('CMap requires square XY calibration in tiff_planes.csv')
            try:
                xy = float(xy_text) if xy_text and '?' not in xy_text else None
            except ValueError:
                raise ValueError('TIFF metadata CSV has an invalid XY value')
            calibration = [value for value in (xy, z) if value is not None]
            if plane < 0 or (calibration and (not np.isfinite(calibration).all() or min(calibration) <= 0)):
                raise ValueError('TIFF metadata CSV contains non-positive or non-finite calibration')
            records.append(dict(filename=row['FileName'], plane=plane, xy=xy, z=z))
    if not records:
        raise ValueError('TIFF metadata CSV is empty')
    return records


def validate_tiff_metadata(records, entries, spacing):
    """Make the selected ZIP planes agree with the inspected CSV report."""
    names = [entry.filename for entry in entries]
    selected = [row for row in records if row['filename'] in names]
    if len(selected) != len(records) and not selected:
        raise ValueError('TIFF metadata CSV has no rows for the selected stack')
    if {row['filename'] for row in selected} != set(names):
        missing = sorted(set(names) - {row['filename'] for row in selected})
        raise ValueError('TIFF metadata CSV is missing selected TIFF files: ' + ', '.join(missing))
    planes = [row['plane'] for row in selected]
    if len(set(planes)) != len(planes) or sorted(planes) != list(range(min(planes), min(planes) + len(planes))):
        raise ValueError('TIFF metadata CSV has missing or duplicate selected plane numbers')
    xy_values = [row['xy'] for row in selected if row['xy'] is not None]
    z_values = [row['z'] for row in selected if row['z'] is not None]
    if xy_values and not all(np.isclose(value, xy_values[0], rtol=1e-6) for value in xy_values):
        raise ValueError('TIFF metadata CSV has inconsistent XY calibration')
    if z_values and not all(np.isclose(value, z_values[0], rtol=1e-6) for value in z_values):
        raise ValueError('TIFF metadata CSV has inconsistent Z calibration')
    measured = ('unavailable' if not xy_values or not z_values else
                f'{xy_values[0]:.8g} × {xy_values[0]:.8g} × {z_values[0]:.8g} µm')
    print('Using inspected TIFF metadata: '
          f'{len(selected)} planes, measured spacing {measured}; '
          f'confirmed CMap spacing {spacing[0]:.8g} × {spacing[0]:.8g} × {spacing[1]:.8g} µm', flush=True)


def run(args, progress):
    xy, dz = args.spacing_um
    if not np.isfinite([xy, dz]).all() or min(xy, dz) <= 0:
        raise ValueError('--spacing-um XY Z requires two positive, finite values in micrometers.')
    output = args.output.expanduser().absolute()
    if not output.name.lower().endswith('.nii.gz'):
        raise ValueError('Output path must end in .nii.gz.')
    if output.resolve() in (args.zip.resolve(), args.csv.resolve()):
        raise ValueError('Choose an output path separate from the inputs.')
    trace = read_trace(args.csv)
    metadata_records = None
    if args.tiff_metadata_csv:
        metadata_records = read_tiff_metadata(args.tiff_metadata_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cmap-', dir=output.parent) as tmp:
        work = Path(tmp)
        tiffs = work / 'tifR'
        with ZipFile(args.zip) as archive:
            time, entries = select_stack(archive, trace, args.timepoint)
            if metadata_records is not None:
                validate_tiff_metadata(metadata_records, entries, (xy, dz))
            progress.update(stage='reading_tiffs', percent=1, timepoint=time, planes_done=0)
            source = stage_stack(archive, entries, tiffs, time, progress)
        progress.update(stage='preparing_volumes', percent=10)
        height, width, depth = source
        grid = (height // 2, width // 2, int(depth * dz / (2 * xy)))
        if min(grid) < 8:
            raise ValueError(f'CMap watershed needs a bigger volume than the derived grid {grid}.')
        voxel_um = np.array(source) * [xy, xy, dz] / grid
        model_grid = model_input_shape(grid)
        seeds, names = nucleus_seeds(trace, time, source, grid)
        print(f'Timepoint {time}: {depth} TIFF planes, {len(names)} nuclei, '
              f'spacing {xy:.6g} × {xy:.6g} × {dz:.6g} µm, physical grid {grid}, '
              f'model input {model_grid}', flush=True)
        data_root = work / 'dataset'
        sample = data_root / EMBRYO
        prefix = f'{EMBRYO}_{time:03d}'
        stack_memb_slices((str(tiffs), str(sample / 'RawMemb'), EMBRYO, time, grid, depth, voxel_um))
        (sample / 'SegNuc').mkdir()
        nib.save(nib.Nifti1Image(seeds, np.eye(4)), sample / 'SegNuc' / f'{prefix}_segNuc.nii.gz')
        cfg = yaml.safe_load((CMAP / 'experiment/TRAIN_TEST.yaml').read_text())
        cfg.update(running_data_dir=str(data_root), running_embryos=[EMBRYO], run_max_times=[1],
                   get_memb_bin=True, get_cell=True, show_snap=False, shape_analysis=False,
                   get_volume_var=False, gui_data=False, trained_model=str(CMAP / 'ckpts/CMap_model_epoch_50.pth'))
        cfg['test_transforms'] = (
            f'Compose([Resize({model_grid}), NumpyType((np.float32, np.float32))])'
        )
        config_file = work / 'capp.yaml'
        config_file.write_text(yaml.safe_dump(cfg))
        progress.update(stage='starting_cmap', percent=20)
        command = [str(PYTHON), str(CMAP / 'test.py'), '--cfg', str(config_file),
                   '--skip-division-combine', '--device', args.device]
        with subprocess.Popen(command, cwd=work) as process:
            try:
                # The one-frame runner creates these files as each stage advances.
                milestones = [(sample / 'PklFile' / f'{prefix}.pkl', 'predicting_membranes', 30),
                              (sample / 'SegMemb' / f'{prefix}_segMemb.nii.gz', 'segmenting_cells', 60)]
                while process.poll() is None:
                    if milestones and milestones[0][0].is_file():
                        _, stage, percent = milestones.pop(0)
                        progress.update(stage=stage, percent=percent)
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command)
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise
        progress.update(stage='validating_labels', percent=90)
        image = nib.load(sample / 'SegCell' / f'{prefix}_segCell.nii.gz')
        labels = np.asanyarray(image.dataobj)
        present = set(np.unique(labels)) - {0}
        if labels.shape != grid or not present or not present.issubset(names):
            raise ValueError('CMap returned unexpected labels, an empty segmentation, or a different grid.')
        missing = set(names) - present
        if missing:
            print('Nuclei without output labels:', ', '.join(names[i] for i in sorted(missing)), file=sys.stderr)
        # Express voxel centers in the original TIFF coordinate frame: X along
        # columns, Y along rows, Z increasing from the first acquired plane.
        sy, sx, sz = voxel_um
        affine = np.array([[0, sx, 0, (sx-xy)/2], [sy, 0, 0, (sy-xy)/2],
                           [0, 0, -sz, (depth-0.5)*dz-sz/2], [0, 0, 0, 1]])
        result = nib.Nifti1Image(labels, affine)
        result.header.set_xyzt_units('micron')
        metadata = dict(timepoint=time, sourceShape=source, sourceSpacingUm=[xy, xy, dz], cellNames=names)
        result.header.extensions.append(nib.nifti1.Nifti1Extension(6, json.dumps(metadata).encode('utf-8')))
        staged = work / 'result.nii.gz'
        progress.update(stage='writing_output', percent=95, cell_count=len(present))
        nib.save(result, staged)
        os.replace(staged, output)
        print(f'Wrote {len(present)} cell labels to {output}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r'''Example
  ./run_cmap.py /path/to/membrane.zip /path/to/tracing.csv /path/to/output.nii.gz \
      --spacing-um 0.091062 0.713349

Poll the JSON file for status (running, completed or failed), stage and percent.
Percent tracks stage milestones. A failed run keeps its last stage and includes an error.
Use separate output and progress paths for concurrent runs.''',
    )
    parser.add_argument('zip', type=Path, help='ZIP of grayscale membrane TIFF planes or a multipage TIFF')
    parser.add_argument('csv', type=Path, help='Tracing CSV with cell,time,x,y,z columns. X and Y are zero-based pixel coordinates. Z starts at plane 1.')
    parser.add_argument('output', type=Path, help='Destination 3D cell-label .nii.gz file')
    parser.add_argument('--timepoint', type=int, help='Frame to use if the inputs cover multiple timepoints')
    parser.add_argument('--progress-file', type=Path, metavar='PATH',
                        help='Live JSON progress file (default: OUTPUT.progress.json)')
    parser.add_argument('--tiff-metadata-csv', type=Path, metavar='PATH',
                        help='Inspected FileName,Plane,XY,Z report from tiff_zip_to_csv.py')
    required = parser.add_argument_group('required option')
    required.add_argument('--spacing-um', type=float, nargs=2, required=True, metavar=('XY', 'Z'),
                          help='Source XY pixel size and Z plane spacing in micrometers (both required)')
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'], default='auto',
                        help='Inference device (default: auto). Use mps for the Apple GPU.')
    args = parser.parse_args()
    try:
        progress = ProgressFile(args)
        try:
            run(args, progress)
        except (Exception, KeyboardInterrupt) as exc:
            progress.update(status='failed', error=str(exc) or type(exc).__name__)
            raise
        progress.update(status='completed', stage='done', percent=100)
    except KeyboardInterrupt:
        parser.exit(130, 'CMap pipeline interrupted.\n')
    except (BadZipFile, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'CMap pipeline failed: {exc}\n')


if __name__ == '__main__':
    main()
