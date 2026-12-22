#!/usr/bin/env python3
"""Calculate 12 shape descriptors, enclosed volume and surface area for labeled cells."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple, Optional, Sequence

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from skimage.measure import marching_cubes


class Descriptors(NamedTuple):
    GeneralSphericity: float
    DiameterSphericity: Optional[float]
    InterceptSphericity: Optional[float]
    MaximumProjectionSphericity: Optional[float]
    HayakawaRoundness: Optional[float]
    SpreadingIndex: float
    ElongationRatio: Optional[float]
    PivotabilityIndex: Optional[float]
    WilsonFlatnessIndex: Optional[float]
    HayakawaFlatnessRatio: Optional[float]
    HuangShapeFactor: Optional[float]
    CoreyShapeFactor: Optional[float]


def _voxel_basis(affine, spacing_um):
    basis = np.asarray(affine[:3, :3], dtype=np.float64)
    if not np.isfinite(basis).all() or np.linalg.matrix_rank(basis) != 3:
        raise ValueError("The NIfTI affine must describe three independent voxel axes")
    if spacing_um is not None:
        spacing = np.asarray(spacing_um, dtype=np.float64)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError("spacing_um needs three finite, positive spacings in I, J, K order")
        basis = basis * (spacing / np.linalg.norm(basis, axis=0))
    # Remove world rotation/reflection. Lengths, angles and voxel shear are preserved.
    _, upper = np.linalg.qr(basis)
    return np.sign(np.diag(upper))[:, None] * upper


def _label_regions(volume):
    if volume.dtype.kind not in "iuf":
        raise ValueError("Expected numeric, nonnegative integer cell labels")
    labels = np.unique(volume.ravel(order="K"))
    if not np.isfinite(labels).all() or np.any(labels < 0):
        raise ValueError("Cell labels must be finite and nonnegative")
    if labels.dtype.kind == "f" and np.any(labels != np.floor(labels)):
        raise ValueError("Expected integer cell labels. Supply a segmented cell volume.")
    if labels.size == 0 or labels[0] != 0:
        labels = np.insert(labels, 0, 0)
    if len(labels) == 1:
        return

    # find_objects indexes by label. Compact IDs keep sparse original labels cheap.
    dense = np.empty(volume.shape, dtype=np.int32, order="F")
    for k in range(volume.shape[2]):
        dense[:, :, k] = np.searchsorted(labels, volume[:, :, k])
    for index, box in enumerate(ndimage.find_objects(dense, max_label=len(labels) - 1), 1):
        yield int(labels[index]), dense[box] == index


def _axis_lengths(mask, basis):
    centers = np.argwhere(mask).astype(np.float64)
    if len(centers) == 1:
        return 0.0, 0.0, 0.0
    centers -= centers.mean(axis=0)
    covariance = basis @ (centers.T @ centers) @ basis.T / (len(centers) - 1)
    _, axes = np.linalg.eigh(covariance)
    lengths = np.sort(np.ptp(centers @ (basis.T @ axes), axis=0))[::-1]
    # Projecting a line or plane can leave round-off in its zero-length axes.
    lengths[lengths < 64 * np.finfo(float).eps * lengths[0]] = 0.0
    return lengths


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _measure_cell(mask, basis):
    # Padding closes the mesh even when the label touches the image boundary.
    vertices, faces, _, _ = marching_cubes(np.pad(mask, 1), level=0.5)
    points = vertices.astype(np.float64) @ basis.T
    points -= points.mean(axis=0)
    p, q, r = points[faces].transpose(1, 0, 2)
    normals = np.cross(q - p, r - p)
    area = np.linalg.norm(normals, axis=1).sum() / 2
    # Signed tetrahedra subtract the enclosed volume of internal cavities.
    volume = abs(np.einsum("ij,ij->", p, normals)) / 6
    hull = ConvexHull(points)
    a, b, c = _axis_lengths(mask, basis)
    descriptors = Descriptors(
        GeneralSphericity=np.cbrt(36 * np.pi * volume**2) / area,
        DiameterSphericity=_ratio(np.cbrt(6 * volume / np.pi), a),
        InterceptSphericity=_ratio(np.cbrt(b * c), np.cbrt(a**2)),
        MaximumProjectionSphericity=_ratio(np.cbrt(c**2), np.cbrt(a * b)),
        HayakawaRoundness=_ratio(volume, area * np.cbrt(a * b * c)),
        SpreadingIndex=np.cbrt(36 * np.pi * hull.volume**2) / hull.area,
        ElongationRatio=_ratio(a, b),
        PivotabilityIndex=_ratio(c, b),
        WilsonFlatnessIndex=_ratio(c, a),
        HayakawaFlatnessRatio=_ratio(a + b, 2 * c),
        HuangShapeFactor=_ratio(b + c, 2 * a),
        CoreyShapeFactor=_ratio(c, np.sqrt(a * b)),
    )
    return descriptors, volume, area


def calculate_shape_descriptors(
    input_path: Path | str,
    output_csv: Path | str,
    *,
    spacing_um: Optional[Sequence[float]] = None,
) -> int:
    """Write one CSV row per positive cell label in a 3D NIfTI and return the row count.

    The affine supplies voxel geometry. Optional I, J, K spacings in micrometers
    replace the affine's voxel lengths while retaining the angles between axes.
    Volume and area use micrometers cubed and squared when the scale is known,
    or native affine units cubed and squared for an uncalibrated image.
    Label 0 is background. A zero denominator produces an empty CSV field.
    """
    source, output = Path(input_path), Path(output_csv)
    if source.resolve() == output.resolve():
        raise ValueError("Choose a CSV output path distinct from the input NIfTI")
    image = nib.load(source)
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) or image.ndim != 3:
        raise ValueError("Expected a 3D NIfTI cell segmentation (.nii or .nii.gz)")
    basis = _voxel_basis(image.affine, spacing_um)
    unit = image.header.get_xyzt_units()[0] if spacing_um is None else "micron"
    um_per_unit = {"micron": 1, "mm": 1_000, "meter": 1_000_000}.get(unit)
    if um_per_unit is None:
        size_columns = ("VolumeNativeUnits3", "SurfaceAreaNativeUnits2")
        scale = 1
    else:
        size_columns = ("VolumeUm3", "SurfaceAreaUm2")
        scale = um_per_unit
    regions = _label_regions(np.asanyarray(image.dataobj))
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(("SegmentationLabel", *Descriptors._fields, *size_columns))
            count = 0
            for label, mask in regions:
                descriptors, volume, area = _measure_cell(mask, basis)
                writer.writerow((label, *descriptors, volume * scale**3, area * scale**2))
                count += 1
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="3D cell label image (.nii or .nii.gz)")
    parser.add_argument("output", type=Path, help="Destination CSV file")
    parser.add_argument("--spacing-um", nargs=3, type=float, metavar=("I", "J", "K"),
                        help="Override NIfTI voxel lengths in array-axis order (micrometers)")
    args = parser.parse_args()
    try:
        count = calculate_shape_descriptors(args.input, args.output, spacing_um=args.spacing_um)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote 12 shape descriptors, volume and surface area for {count} cells to {args.output}")


if __name__ == "__main__":
    main()
