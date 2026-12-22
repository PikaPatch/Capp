#!/usr/bin/env python3
"""Estimate nuclei centers from a 3D rawNuc NIfTI volume and save them as CSV.

The input is an intensity image, not an instance-label volume. This script
thresholds and smooths the image, uses distance-transform maxima as watershed
seeds, and reports an intensity-weighted center for each detected region.

Example:
    python raw_nuc_to_csv.py sample_rawNuc.nii.gz
    python raw_nuc_to_csv.py sample_rawNuc.nii.gz -o sample_nuclei.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate 3D nuclei centers from a rawNuc intensity NIfTI and "
            "write one CSV row per detected nucleus."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Input 3D rawNuc .nii or .nii.gz volume")
    parser.add_argument("--labels-output", type=Path,
                        help="Save the detected regions as a NIfTI labelled by CSV NucleusID")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output CSV path (defaults to <input>_locations.csv)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Absolute intensity threshold. By default an Otsu threshold is used.",
    )
    parser.add_argument(
        "--threshold-scale",
        type=float,
        default=0.8,
        help="Multiply the automatic Otsu threshold by this value.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma in voxels before detection.",
    )
    parser.add_argument(
        "--min-distance",
        type=int,
        default=12,
        help="Minimum separation between watershed seeds, in voxels.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=20,
        help="Discard detected regions smaller than this many voxels.",
    )
    return parser.parse_args()


def detect_nuclei(
    image: nib.spatialimages.SpatialImage,
    threshold: float | None,
    threshold_scale: float,
    sigma: float,
    min_distance: int,
    min_size: int,
    labels_output: Path | None = None,
) -> tuple[list[dict[str, float | int]], float]:
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got shape {data.shape}")

    finite = np.isfinite(data)
    if not finite.any():
        raise ValueError("The input volume contains no finite intensity values")
    if not finite.all():
        data = data.copy()
        data[~finite] = 0

    if float(np.max(data)) <= float(np.min(data)):
        raise ValueError("The input volume has no intensity contrast")

    smoothed = ndimage.gaussian_filter(data, sigma=sigma) if sigma > 0 else data
    if threshold is None:
        selected_threshold = float(threshold_otsu(smoothed)) * threshold_scale
    else:
        selected_threshold = threshold

    foreground = smoothed > selected_threshold
    if not foreground.any():
        raise ValueError(
            f"No foreground voxels exceed threshold {selected_threshold:.6g}. "
            "Lower --threshold or --threshold-scale."
        )

    distance = ndimage.distance_transform_edt(foreground)
    peaks = peak_local_max(
        distance,
        min_distance=min_distance,
        threshold_abs=1.0,
        labels=foreground.astype(np.uint8),
        exclude_border=False,
    )
    if len(peaks) == 0:
        raise ValueError(
            "No nucleus seeds were found. Lower --min-distance or adjust the threshold."
        )

    markers = np.zeros(data.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1, dtype=np.int32)
    regions = watershed(-distance, markers, mask=foreground)

    sizes = np.bincount(regions.ravel(), minlength=len(peaks) + 1)
    region_ids = np.flatnonzero(sizes >= min_size)
    region_ids = region_ids[region_ids != 0]
    if len(region_ids) == 0:
        raise ValueError(
            f"All detected regions are smaller than --min-size {min_size}."
        )

    weights = np.maximum(smoothed - selected_threshold, 0)
    centers = ndimage.center_of_mass(weights, labels=regions, index=region_ids)
    means = ndimage.mean(data, labels=regions, index=region_ids)
    peaks_by_region = ndimage.maximum(data, labels=regions, index=region_ids)

    rows: list[dict[str, float | int]] = []
    for index, region_id in enumerate(region_ids):
        center = centers[index]
        if not np.all(np.isfinite(center)):
            center = ndimage.center_of_mass(regions == region_id)
        rows.append(
            {
                "region_id": int(region_id),
                "voxel_x": float(center[0]),
                "voxel_y": float(center[1]),
                "voxel_z": float(center[2]),
                "voxel_count": int(sizes[region_id]),
                "mean_intensity": float(means[index]),
                "peak_intensity": float(peaks_by_region[index]),
            }
        )

    rows.sort(key=lambda row: (row["voxel_z"], row["voxel_y"], row["voxel_x"]))
    label_ids = np.zeros(len(sizes), dtype=np.int32) if labels_output is not None else None
    for nucleus_id, row in enumerate(rows, start=1):
        region_id = int(row.pop("region_id"))
        if label_ids is not None:
            label_ids[region_id] = nucleus_id
    if labels_output is not None:
        header = image.header.copy()
        header.set_data_dtype(label_ids.dtype)
        labels_output.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(label_ids[regions], image.affine, header), str(labels_output))
    return rows, selected_threshold


def write_csv(
    output_path: Path,
    rows: list[dict[str, float | int]],
    affine: np.ndarray,
    spatial_units: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "NucleusID",
        "VoxelX",
        "VoxelY",
        "VoxelZ",
        "RAS_X",
        "RAS_Y",
        "RAS_Z",
        "RAS_Units",
        "VoxelCount",
        "MeanIntensity",
        "PeakIntensity",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for nucleus_id, row in enumerate(rows, start=1):
            voxel_center = np.array(
                [row["voxel_x"], row["voxel_y"], row["voxel_z"]], dtype=float
            )
            ras_center = nib.affines.apply_affine(affine, voxel_center)
            writer.writerow(
                {
                    "NucleusID": nucleus_id,
                    "VoxelX": f"{row['voxel_x']:.3f}",
                    "VoxelY": f"{row['voxel_y']:.3f}",
                    "VoxelZ": f"{row['voxel_z']:.3f}",
                    "RAS_X": f"{ras_center[0]:.6f}",
                    "RAS_Y": f"{ras_center[1]:.6f}",
                    "RAS_Z": f"{ras_center[2]:.6f}",
                    "RAS_Units": spatial_units,
                    "VoxelCount": row["voxel_count"],
                    "MeanIntensity": f"{row['mean_intensity']:.6f}",
                    "PeakIntensity": f"{row['peak_intensity']:.6f}",
                }
            )


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input NIfTI file does not exist: {input_path}")
    if args.threshold_scale <= 0:
        raise ValueError("--threshold-scale must be greater than zero")
    if args.sigma < 0:
        raise ValueError("--sigma must be zero or greater")
    if args.min_distance < 1:
        raise ValueError("--min-distance must be at least 1 voxel")
    if args.min_size < 1:
        raise ValueError("--min-size must be at least 1 voxel")

    output_path = args.output
    if output_path is None:
        filename = input_path.name
        if filename.endswith(".nii.gz"):
            filename = filename[:-7]
        elif filename.endswith(".nii"):
            filename = filename[:-4]
        output_path = input_path.with_name(f"{filename}_locations.csv")
    output_path = output_path.expanduser().resolve()
    labels_output = args.labels_output.expanduser().resolve() if args.labels_output else None
    if labels_output in (input_path, output_path):
        raise ValueError("--labels-output must be distinct from the input and CSV paths")

    image = nib.load(str(input_path))
    rows, selected_threshold = detect_nuclei(
        image=image,
        threshold=args.threshold,
        threshold_scale=args.threshold_scale,
        sigma=args.sigma,
        min_distance=args.min_distance,
        min_size=args.min_size,
        labels_output=labels_output,
    )
    spatial_units, _ = image.header.get_xyzt_units()
    write_csv(output_path, rows, image.affine, spatial_units or "unknown")

    print(f"Input: {input_path}")
    print(f"Threshold: {selected_threshold:.6g}")
    print(f"Detected nuclei: {len(rows)}")
    print(f"CSV: {output_path}")


if __name__ == "__main__":
    main()
