#!/usr/bin/env python3
"""Prepare smaller CellAtlas-style m2nGAN input and restore its output grid.

The pseudo-input kernels and resampling sequence are adapted from CellAtlasDemo's
``m2ngan/workflows.py`` by chiellini, Copyright 2024, under the MIT License.
The license text is in ``third_party_licenses/CellAtlasDemo-m2ngan-LICENSE.txt``.
"""

import argparse
from functools import lru_cache
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.transform import resize


@lru_cache(maxsize=None)
def center_kernel(radius):
    if radius <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    return ndimage.iterate_structure(ndimage.generate_binary_structure(3, 1), radius)


@lru_cache(maxsize=None)
def opened_center_kernel(draw_radius, opening_radius):
    center = center_kernel(draw_radius).astype(np.float32)
    if opening_radius <= 0:
        return center
    eroded_radius = int(math.floor(draw_radius - opening_radius * math.sqrt(3)))
    if eroded_radius < 0:
        return np.zeros_like(center, dtype=np.float32)

    inner = np.zeros(center.shape, dtype=bool)
    inner_kernel = center_kernel(eroded_radius)
    start = (np.asarray(center.shape) - np.asarray(inner_kernel.shape)) // 2
    stop = start + np.asarray(inner_kernel.shape)
    inner[tuple(slice(int(a), int(b)) for a, b in zip(start, stop))] = inner_kernel
    opened = ndimage.distance_transform_edt(~inner) <= opening_radius
    return (opened & center.astype(bool)).astype(np.float32)


def paste_kernel(target, center, kernel):
    half = np.asarray(kernel.shape) // 2
    start = center - half
    stop = start + np.asarray(kernel.shape)
    destination_start = np.maximum(start, 0)
    destination_stop = np.minimum(stop, target.shape)
    if np.any(destination_start >= destination_stop):
        return
    source_start = destination_start - start
    source_stop = source_start + (destination_stop - destination_start)
    destination = tuple(slice(int(a), int(b)) for a, b in zip(destination_start, destination_stop))
    source = tuple(slice(int(a), int(b)) for a, b in zip(source_start, source_stop))
    target[destination] = np.maximum(target[destination], kernel[source])


def generate_pseudo_input(segcell_path, output_path, timepoint):
    source = nib.load(str(segcell_path))
    segmented = np.asanyarray(source.dataobj).astype(np.int32, copy=False)
    pseudo = np.zeros(segmented.shape, dtype=np.float32)
    minimum_radius = 16 - math.log2(timepoint + 1) * 1.5
    opening_radius = max(0, int(16 - math.log2(timepoint + 1) * 2))

    for label, label_slice in enumerate(ndimage.find_objects(segmented), start=1):
        if label_slice is None:
            continue
        mask = segmented[label_slice] == label
        volume_size = int(mask.sum())
        if volume_size == 0:
            continue
        radius = int((volume_size * 3 / (4 * math.pi)) ** (1 / 3) + 1)
        if radius < minimum_radius:
            continue
        local_center = np.asarray(np.where(mask), dtype=np.float64).mean(axis=1)
        offset = np.asarray([axis_slice.start for axis_slice in label_slice], dtype=np.float64)
        center = (offset + local_center).astype(int)
        paste_kernel(pseudo, center, opened_center_kernel(radius // 2, opening_radius))

    if not np.any(pseudo):
        raise ValueError('The cell segmentation produced an empty pseudo-nucleus input.')

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    index_space = nib.Nifti1Image(pseudo, np.eye(4))
    nib.save(index_space, str(output_path))

    image = sitk.ReadImage(str(output_path))
    old_size = np.asarray(image.GetSize(), dtype=np.float64)
    old_spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    new_spacing = np.full(3, 1.6, dtype=np.float64)
    new_size = np.maximum(1, np.ceil(old_size * old_spacing / new_spacing)).astype(int)
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([int(value) for value in new_size])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputSpacing(tuple(new_spacing))
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    sitk.WriteImage(resampler.Execute(image), str(output_path))
    print(f'Prepared m2nGAN input with shape {tuple(new_size)} at 1.6-voxel spacing.', flush=True)


def restore_output(segcell_path, generated_path, output_path):
    generated = np.asanyarray(nib.load(str(generated_path)).dataobj).astype(np.float32, copy=False)
    reference = nib.load(str(segcell_path))
    restored = resize(generated, output_shape=reference.shape, preserve_range=True,
                      order=1, anti_aliasing=True)
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.clip(restored, 0, 255).astype(np.uint8),
                             reference.affine, header=header), str(output_path))
    print(f'Restored m2nGAN output to segmentation shape {reference.shape}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='Create smaller pseudo-nucleus input from segCell NIfTI.')
    prepare.add_argument('segcell', type=Path)
    prepare.add_argument('output', type=Path)
    prepare.add_argument('--timepoint', type=int, required=True)
    restore = commands.add_parser('restore', help='Resize m2nGAN output onto the segCell NIfTI grid.')
    restore.add_argument('segcell', type=Path)
    restore.add_argument('generated', type=Path)
    restore.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.timepoint < 0:
            parser.error('--timepoint must be zero or greater')
        generate_pseudo_input(args.segcell, args.output, args.timepoint)
    else:
        restore_output(args.segcell, args.generated, args.output)


if __name__ == '__main__':
    main()
