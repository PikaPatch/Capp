#!/usr/bin/env python3
"""Convert a 3D labeled NIfTI volume into a self-contained glTF scene."""

from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes


DEFAULT_CONFIG = Path(__file__).with_name("pipeline.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turn an integer-labeled .nii or .nii.gz volume into glTF meshes."
    )
    parser.add_argument("input", type=Path, help="Input 3D label volume")
    parser.add_argument("output", type=Path, help="Directory for glTF and metadata")
    parser.add_argument("--progress-file", type=Path, help="Atomic JSON progress for mesh export")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sample", default=None)
    parser.add_argument("--timepoint", type=int, default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--cells", type=Path, default=None, help="Optional cells.json")
    parser.add_argument(
        "--source-shape",
        type=int,
        nargs=3,
        metavar=("I", "J", "K"),
        help="Record original TIFF dimensions in NIfTI axis order",
    )
    parser.add_argument(
        "--source-voxel-size-um",
        type=float,
        nargs=3,
        metavar=("I", "J", "K"),
        help="Record original TIFF spacing in micrometers, in NIfTI axis order",
    )
    parser.add_argument(
        "--orientation-matrix",
        type=float,
        nargs=9,
        metavar=(
            "M11",
            "M12",
            "M13",
            "M21",
            "M22",
            "M23",
            "M31",
            "M32",
            "M33",
        ),
        help="Row-major 3x3 matrix mapping centered voxel IJK to output XYZ",
    )
    parser.add_argument(
        "--surface-level",
        type=float,
        default=None,
        help="Marching-cubes isovalue, default is read from config",
    )
    parser.add_argument(
        "--no-center",
        action="store_true",
        help="Keep the volume origin at the output origin instead of centering it",
    )
    return parser.parse_args()


def read_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Could not read config file {}: {}".format(path, error))
    if not isinstance(config, dict):
        raise ValueError("The config file must contain a JSON object")
    return config


def read_cells(path: Path | None) -> dict[int, dict[str, Any]]:
    if path is None:
        return {}
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Could not read cells file {}: {}".format(path, error))
    if not isinstance(records, list):
        raise ValueError("The cells file must contain a JSON array")

    cells = {}
    for record in records:
        if not isinstance(record, dict) or "segmentationLabel" not in record:
            raise ValueError("Each cells.json record needs a segmentationLabel")
        label = int(record["segmentationLabel"])
        if label in cells:
            raise ValueError("Duplicate segmentationLabel {} in cells.json".format(label))
        cells[label] = record
    return cells


def validate_options(
    args: argparse.Namespace, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    source_shape = np.asarray(
        args.source_shape or config.get("source_shape_ijk", [512, 712, 92]),
        dtype=np.float64,
    )
    source_voxel_size = np.asarray(
        args.source_voxel_size_um
        or config.get("source_voxel_size_um_ijk", [0.09, 0.09, 0.42]),
        dtype=np.float64,
    )
    if args.orientation_matrix is None:
        orientation = np.asarray(
            config.get("orientation_matrix", [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
            dtype=np.float64,
        )
    else:
        orientation = np.asarray(args.orientation_matrix, dtype=np.float64).reshape(3, 3)

    if (
        source_shape.shape != (3,)
        or not np.isfinite(source_shape).all()
        or np.any(source_shape <= 0)
    ):
        raise ValueError("source_shape_ijk must contain three positive dimensions")
    if (
        source_voxel_size.shape != (3,)
        or not np.isfinite(source_voxel_size).all()
        or np.any(source_voxel_size <= 0)
    ):
        raise ValueError("source_voxel_size_um_ijk must contain three positive values")
    if orientation.shape != (3, 3) or not np.isfinite(orientation).all():
        raise ValueError("orientation_matrix must be a finite 3x3 matrix")
    if abs(float(np.linalg.det(orientation))) < 1e-10:
        raise ValueError("orientation_matrix must be invertible")

    center_volume = bool(config.get("center_volume", True)) and not args.no_center
    surface_level = args.surface_level
    if surface_level is None:
        surface_level = float(config.get("surface_level", 0.5))
    return source_shape, source_voxel_size, orientation, center_volume, surface_level


def source_metadata(args, image, configured_shape, configured_spacing):
    """Resolve acquisition details for the manifest without scaling mesh vertices."""
    if args.source_shape is not None or args.source_voxel_size_um is not None:
        return (
            np.asarray(args.source_shape or configured_shape, dtype=np.float64),
            np.asarray(args.source_voxel_size_um or configured_spacing, dtype=np.float64),
        )

    unit_to_um = {"meter": 1e6, "mm": 1e3, "micron": 1.0}
    factor = unit_to_um.get(image.header.get_xyzt_units()[0])
    header_spacing = None
    if factor is not None:
        header_spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64) * factor
        if not np.isfinite(header_spacing).all() or np.any(header_spacing <= 0):
            raise ValueError("NIfTI voxel sizes must be positive and finite")

    if header_spacing is None:
        shape = np.asarray(configured_shape, dtype=np.float64)
        spacing = np.asarray(configured_spacing, dtype=np.float64)
    else:
        shape = np.asarray(image.shape, dtype=np.float64)
        spacing = header_spacing
    for extension in image.header.extensions:
        if extension.get_code() != 6:
            continue
        try:
            metadata = json.loads(extension.get_content())
            if not isinstance(metadata, dict):
                continue
            original_shape = np.asarray(metadata.get("sourceShape", []), dtype=np.float64)
            original_spacing = np.asarray(metadata.get("sourceSpacingUm", []), dtype=np.float64)
        except (ValueError, TypeError, NotImplementedError):
            continue
        valid_metadata = (
            original_shape.shape == original_spacing.shape == (3,)
            and np.isfinite(original_shape).all()
            and np.isfinite(original_spacing).all()
            and np.all(original_shape > 0)
            and np.all(original_spacing > 0)
        )
        if valid_metadata and header_spacing is not None:
            valid_metadata = np.allclose(
                original_shape * original_spacing / np.asarray(image.shape, dtype=np.float64),
                header_spacing,
                rtol=1e-5,
                atol=1e-8,
            )
        if valid_metadata:
            return original_shape, original_spacing
    return shape, spacing


def cell_color(index: int) -> np.ndarray:
    hue = (index * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.56, 0.95)
    return np.asarray(
        [round(red * 255), round(green * 255), round(blue * 255), 255],
        dtype=np.uint8,
    )


def load_label_volume(path: Path) -> np.ndarray:
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError("Expected a 3D NIfTI volume, found shape {}".format(image.shape))
    volume = np.asanyarray(image.dataobj)
    if np.issubdtype(volume.dtype, np.integer) or np.issubdtype(
        volume.dtype, np.bool_
    ):
        has_valid_labels = not np.any(volume < 0)
    elif np.issubdtype(volume.dtype, np.floating):
        if not np.isfinite(volume).all():
            raise ValueError("The label volume contains NaN or infinite values")
        has_valid_labels = not np.any(volume < 0) and np.array_equal(
            volume, np.floor(volume)
        )
    else:
        raise ValueError("The label volume must use an integer or floating-point type")
    if not has_valid_labels:
        raise ValueError("The label volume must contain non-negative integer labels")
    return volume


def export_volume(args: argparse.Namespace, progress=None) -> dict[str, Any]:
    config = read_config(args.config)
    configured_shape, configured_spacing, orientation, center_volume, surface_level = (
        validate_options(args, config)
    )
    volume = load_label_volume(args.input)
    image = nib.load(str(args.input))
    source_shape, source_voxel_size = source_metadata(
        args, image, configured_shape, configured_spacing
    )
    nifti_voxel_size = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    nifti_unit = image.header.get_xyzt_units()[0]
    labels, counts = np.unique(volume, return_counts=True)
    foreground_labels = labels[labels > 0]
    if len(foreground_labels) == 0:
        raise ValueError("The input volume does not contain any positive cell labels")

    slices_by_label = ndimage.find_objects(volume, max_label=int(foreground_labels[-1]))
    center = (np.asarray(volume.shape, dtype=np.float64) - 1.0) / 2.0
    if not center_volume:
        center = np.zeros(3, dtype=np.float64)

    cell_records = read_cells(args.cells)
    scene = trimesh.Scene()
    locations = []
    cell_count_by_label = {int(label): int(count) for label, count in zip(labels, counts)}
    bounds = []

    if progress:
        progress.update(stage='meshing', meshes_done=0, meshes_total=len(foreground_labels))
    for index, raw_label in enumerate(foreground_labels, start=1):
        label = int(raw_label)
        crop_slices = slices_by_label[label - 1]
        if crop_slices is None:
            raise ValueError("Could not find voxels for label {}".format(label))
        crop = volume[crop_slices]
        mask = crop == label
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        vertices, faces, _, _ = marching_cubes(
            padded.astype(np.uint8), level=surface_level, allow_degenerate=False
        )

        crop_origin = np.asarray([axis.start for axis in crop_slices], dtype=np.float64)
        vertices = vertices - 1.0 + crop_origin
        voxel_vertices = vertices - center
        output_vertices = voxel_vertices @ orientation.T
        if np.linalg.det(orientation) < 0:
            faces = faces[:, ::-1]

        cell_record = cell_records.get(label, {})
        cell_name = cell_record.get("name")
        node_name = str(cell_name) if cell_name else "Cell {}".format(index)
        voxel_count = cell_count_by_label[label]
        mean_ijk = np.asarray(ndimage.center_of_mass(mask), dtype=np.float64) + crop_origin
        location_xyz = cell_record.get("nucleusXYZ")
        if location_xyz is None:
            location_xyz = [float(mean_ijk[1]), float(mean_ijk[0]), float(mean_ijk[2])]
        if len(location_xyz) != 3:
            raise ValueError(
                "nucleusXYZ for label {} must contain three coordinates".format(label)
            )

        extras = {
            "segmentationLabel": label,
            "voxelCount": voxel_count,
            "locationXYZ": [float(value) for value in location_xyz],
        }
        if cell_name:
            extras["cellName"] = str(cell_name)

        mesh = trimesh.Trimesh(vertices=output_vertices, faces=faces, process=False)
        mesh.visual.vertex_colors = np.tile(cell_color(index - 1), (len(vertices), 1))
        scene.add_geometry(mesh, node_name=node_name, geom_name=node_name, metadata=extras)
        locations.append(
            {
                "name": node_name,
                "segmentationLabel": label,
                "locationXYZ": extras["locationXYZ"],
                "voxelCount": voxel_count,
            }
        )
        bounds.append(
            [output_vertices.min(axis=0).tolist(), output_vertices.max(axis=0).tolist()]
        )

        if progress:
            progress.update(meshes_done=index, percent=95 * index // len(foreground_labels))

    if progress:
        progress.update(stage='writing_scene', percent=96)
    sample = args.sample or args.input.name.split("_")[0]
    method = args.method or str(config.get("method", "CMap"))
    info = {
        "sample": sample,
        "timepoint": args.timepoint,
        "method": method,
        "inputFile": str(args.input.resolve()),
        "inputShapeIJK": [int(value) for value in volume.shape],
        "sourceShapeIJK": [int(value) for value in source_shape],
        "sourceVoxelSizeUmIJK": [float(value) for value in source_voxel_size],
        "niftiVoxelSizeIJK": [float(value) for value in nifti_voxel_size],
        "niftiSpatialUnit": nifti_unit,
        "coordinateSpace": "voxel",
        "scalingApplied": False,
        "orientationMatrix": orientation.tolist(),
        "centerVolume": center_volume,
        "cellCount": len(foreground_labels),
        "surfaceLevel": surface_level,
        "boundsXYZVoxel": [
            [
                float(min(bound[0][axis] for bound in bounds)),
                float(max(bound[1][axis] for bound in bounds)),
            ]
            for axis in range(3)
        ],
    }
    scene.metadata.update(info)

    args.output.mkdir(parents=True, exist_ok=True)
    gltf_files = trimesh.exchange.gltf.export_gltf(
        scene, merge_buffers=True, embed_buffers=True, include_normals=True
    )
    gltf_path = args.output / "aligned.gltf"
    gltf_path.write_bytes(gltf_files["model.gltf"])
    (args.output / "locations.json").write_text(
        json.dumps(locations, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "model_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    return info


def main() -> int:
    args = parse_args()
    progress = None
    if args.progress_file:
        reserved = [args.input, args.config, args.cells, args.output]
        reserved.extend(args.output / name for name in ('aligned.gltf', 'locations.json', 'model_info.json'))
        if any(p and p.resolve() == args.progress_file.resolve() for p in reserved):
            print('Choose a separate progress file for mesh export.', file=sys.stderr)
            return 1
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'Capp'))
        from controller.files import StageProgress
        progress = StageProgress(args.progress_file)
    try:
        info = export_volume(args, progress)
        if progress:
            progress.update(status='completed', stage='done', percent=100)
    except (OSError, ValueError, RuntimeError) as error:
        if progress:
            progress.update(status='failed', error=str(error))
        print("CMap-to-glTF conversion failed: {}".format(error), file=sys.stderr)
        return 1
    print(
        "Wrote {} cells to {}".format(
            info["cellCount"], (args.output / "aligned.gltf").resolve()
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
