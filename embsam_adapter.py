#!/usr/bin/env python3
"""Compose EmbSAM per-cell masks into Capp's canonical labeled segmentation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def _cell_name(path: Path, prefix: str) -> str:
    name = path.name[:-7] if path.name.endswith('.nii.gz') else path.stem
    if not name.startswith(prefix) or name[len(prefix):] == '':
        raise ValueError(f'EmbSAM mask {path.name} does not match expected prefix {prefix!r}')
    return name[len(prefix):]


def compose(result_dir: Path, prefix: str, output: Path, cells_json: Path,
            geometry_json: Path, source_shape: tuple[int, int, int],
            spacing_um: tuple[float, float, float], tracing_csv: Path | None = None,
            timepoint: int | None = None) -> dict:
    masks = sorted(result_dir.glob(f'{prefix}*.nii.gz'))
    if not masks:
        raise ValueError(f'EmbSAM produced no masks in {result_dir}')
    first = nib.load(str(masks[0]))
    shape = tuple(int(value) for value in first.shape)
    if len(shape) != 3:
        raise ValueError(f'EmbSAM masks must be 3D, found {shape}')
    spacing = np.asarray(spacing_um, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Spacing must contain three positive values in I, J, K order')
    output_spacing = np.asarray(source_shape, dtype=float) * spacing / np.asarray(shape, dtype=float)
    affine = np.diag([*output_spacing, 1.0])
    labels = np.zeros(shape, dtype=np.uint32)
    cells = []
    overlap_count = np.zeros(shape, dtype=np.uint16)
    trace_rows = {}
    if tracing_csv and tracing_csv.is_file():
        with tracing_csv.open(newline='', encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                if timepoint is None or int(float(row['time'])) == timepoint:
                    name = row['cell'].strip()
                    if not name:
                        raise ValueError('Tracing CSV contains an empty cell name')
                    if name in trace_rows:
                        raise ValueError(f'Tracing CSV contains duplicate cell name {name!r} at this timepoint')
                    trace_rows[name] = row
    mask_names = [_cell_name(path, prefix) for path in masks]
    mask_seeds = {}
    for label, (name, path) in enumerate(zip(mask_names, masks), start=1):
        image = nib.load(str(path))
        if tuple(image.shape) != shape:
            raise ValueError(f'EmbSAM mask {path.name} has shape {image.shape}, expected {shape}')
        mask = np.asanyarray(image.dataobj) != 0
        if not np.any(mask):
            raise ValueError(f'EmbSAM mask {path.name} is empty')
        overlap_count += mask
        trace = trace_rows.get(name)
        if trace:
            # EmbSAM reorders X/Y into array I/J and rescales the traced Z
            # coordinate directly into data_shape, with source Z one-based.
            point = np.asarray([
                float(trace['y']) * shape[0] / source_shape[0],
                float(trace['x']) * shape[1] / source_shape[1],
                float(trace['z']) * shape[2] / source_shape[2],
            ], dtype=float)
            point = np.clip(point, 0, np.asarray(shape, dtype=float) - 1)
            point_source = 'tracing_coordinate'
        else:
            from scipy.ndimage import center_of_mass
            point = np.asarray(center_of_mass(mask), dtype=float)
            point_source = 'mask_centroid'
        mask_seeds[label] = (name, point, point_source, trace)
        cells.append({
            'segmentationLabel': label,
            'name': name,
            **({'trace': trace} if trace else {}),
            'overlapAssignmentPointIJK': point.tolist(),
            'overlapAssignmentPointSource': point_source,
        })
    overlap_voxels = np.where(overlap_count > 1)
    overlap_total = len(overlap_voxels[0])
    best_distance = np.full(overlap_total, np.inf, dtype=np.float32)
    best_label = np.zeros(overlap_total, dtype=np.uint32)
    for label, path in enumerate(masks, start=1):
        mask = np.asanyarray(nib.load(str(path)).dataobj) != 0
        unique = mask & (overlap_count == 1)
        labels[unique] = label
        if overlap_total:
            included = mask[overlap_voxels]
            positions = np.flatnonzero(included)
            if positions.size:
                _, point, _, _ = mask_seeds[label]
                distance = sum(
                    ((overlap_voxels[axis][positions] - point[axis])
                     * output_spacing[axis]) ** 2
                    for axis in range(3)
                )
                improve = distance < best_distance[positions]
                selected = positions[improve]
                best_distance[selected] = distance[improve]
                best_label[selected] = label
    if overlap_total:
        labels[tuple(axis[best_label > 0] for axis in overlap_voxels)] = best_label[best_label > 0]
    voxel_counts = {str(label): int(np.count_nonzero(labels == label))
                    for label in range(1, len(masks) + 1)}
    empty_names = [mask_seeds[int(label)][0] for label, count in voxel_counts.items() if count == 0]
    if empty_names:
        raise ValueError(f'Overlap assignment removed all voxels from cells {empty_names}')
    for cell in cells:
        cell['voxelCount'] = voxel_counts[str(cell['segmentationLabel'])]
    output.parent.mkdir(parents=True, exist_ok=True)
    header = first.header.copy()
    header.set_data_dtype(np.uint32)
    header.set_xyzt_units('micron')
    cell_names = {str(cell['segmentationLabel']): cell['name'] for cell in cells}
    header.extensions.clear()
    # NIfTI code 6 is the portable comment extension.  The JSON payload is
    # consumed by Capp's validators and by the glTF exporter.
    header.extensions.append(nib.nifti1.Nifti1Extension(6, json.dumps({
        'method': 'EmbSAM', 'sourceShape': list(source_shape),
        'sourceSpacingUm': spacing.tolist(), 'timepoint': timepoint,
        'cellNames': cell_names,
    }).encode('utf-8')))
    nib.save(nib.Nifti1Image(labels, affine, header=header), str(output))
    cells_json.parent.mkdir(parents=True, exist_ok=True)
    cells_json.write_text(json.dumps({
        'schemaVersion': 1, 'shapeIJK': list(shape), 'cells': cells,
        'overlapRule': 'assign shared voxels to nearest traced coordinate; use mask centroid when trace is unavailable; ties go to the lower label',
    }, indent=2) + '\n', encoding='utf-8')
    geometry = {
        'schemaVersion': 1,
        'sourceShapeIJK': list(source_shape),
        'outputShapeIJK': list(shape),
        'sourceVoxelSizeUmIJK': spacing.tolist(),
        'outputVoxelSizeUmIJK': output_spacing.tolist(),
        'affine': affine.tolist(),
        'axisOrder': 'IJK',
        'resampling': 'EmbSAM data_shape resampling followed by canonical affine assignment',
        'overlapRule': 'assign shared voxels to nearest traced coordinate; use mask centroid when trace is unavailable; ties go to the lower label',
        'overlapVoxelCount': overlap_total,
        'cellCount': len(cells),
    }
    geometry_json.parent.mkdir(parents=True, exist_ok=True)
    geometry_json.write_text(json.dumps(geometry, indent=2) + '\n', encoding='utf-8')
    return {'shape': list(shape), 'cell_count': len(cells), 'voxels': voxel_counts,
            'overlap_voxel_count': overlap_total, 'cells': cells, 'geometry': geometry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_dir', type=Path)
    parser.add_argument('prefix')
    parser.add_argument('output', type=Path)
    parser.add_argument('--cells-json', type=Path, required=True)
    parser.add_argument('--geometry-json', type=Path, required=True)
    parser.add_argument('--source-shape', type=int, nargs=3, required=True, metavar=('I', 'J', 'K'))
    parser.add_argument('--spacing-um', type=float, nargs=3, required=True, metavar=('I', 'J', 'K'))
    parser.add_argument('--tracing-csv', type=Path)
    parser.add_argument('--timepoint', type=int)
    args = parser.parse_args()
    result = compose(args.result_dir, args.prefix, args.output, args.cells_json,
                     args.geometry_json, tuple(args.source_shape), tuple(args.spacing_um),
                     args.tracing_csv, args.timepoint)
    print(json.dumps({key: result[key] for key in ('shape', 'cell_count')}), flush=True)


if __name__ == '__main__':
    main()
