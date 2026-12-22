"""Remove selected cell labels from a 3D segmentation NIfTI."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
from typing import Iterable

import nibabel as nib
import numpy as np


def remove_labels(
    input_path: str | os.PathLike[str],
    labels: Iterable[int],
    output_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Set selected cell labels to background and save a corrected NIfTI.

    Write segCell.Cor.nii.gz beside the input by default. Preserve the source
    geometry, metadata and remaining IDs. Duplicate or absent IDs are ignored.
    """
    source = Path(input_path)
    destination = Path(output_path) if output_path is not None else source.with_name('segCell.Cor.nii.gz')
    if not destination.name.endswith('.nii.gz'):
        raise ValueError('Output must be a .nii.gz file')
    if source.resolve() == destination.resolve():
        raise ValueError('Output path must differ from the input path')

    requested = set()
    for label in labels:
        if isinstance(label, bool) or not isinstance(label, (int, np.integer)) or label <= 0:
            raise ValueError('Cell label IDs must be positive integers')
        requested.add(int(label))
    if not requested:
        raise ValueError('Supply at least one label to remove')

    image = nib.load(source)
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) or image.ndim != 3:
        raise ValueError('Input must be a 3D NIfTI segmentation')

    corrected = np.array(image.dataobj, copy=True)
    if corrected.dtype.kind not in 'uif' or np.any(corrected < 0):
        raise ValueError('Segmentation labels must be nonnegative integers')
    if corrected.dtype.kind == 'f':
        if not np.isfinite(corrected).all() or np.any(corrected != np.floor(corrected)):
            raise ValueError('Segmentation labels must be finite integers')
    maximum = int(corrected.max(initial=0))
    ids = np.array([label for label in requested if label <= maximum], dtype=corrected.dtype)
    corrected[np.isin(corrected, ids)] = 0

    destination.parent.mkdir(parents=True, exist_ok=True)
    result = image.__class__(corrected, image.affine, header=image.header)
    result.set_data_dtype(corrected.dtype)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        temporary_path = Path(staging) / destination.name
        nib.save(result, temporary_path)
        temporary_path.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Input segCell NIfTI (.nii or .nii.gz)')
    parser.add_argument('labels', type=int, nargs='+', help='Cell label IDs to remove')
    parser.add_argument('-o', '--output', type=Path,
                        help='Output path (default: segCell.Cor.nii.gz beside input)')
    args = parser.parse_args()
    try:
        output = remove_labels(args.input, args.labels, args.output)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(output)


if __name__ == '__main__':
    main()
