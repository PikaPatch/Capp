#!/usr/bin/env python3
"""Export CTransformer voxel contacts as NIfTI masks and a pair-wise glTF scene."""

from __future__ import annotations

import argparse
import colorsys
import csv
import json
from pathlib import Path
import sys
from typing import Any

import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

CAPP = Path(__file__).resolve().parents[2]
ROOT = CAPP.parent
sys.path.insert(0, str(CAPP))
from controller.files import StageProgress
sys.path.insert(0, str(ROOT / 'CTransformer'))
from contact_measurement import (CONTACT_AREA_WEIGHT, build_contact_shell,
                                 find_contact_pairs, load_contact_cache,
                                 pair_contact_mask, segmentation_checksum)


DEFAULT_SPACING_UM = (0.18, 0.18, 0.18056075)
DEFAULT_ORIENTATION = (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
CONTACT_WEIGHT = CONTACT_AREA_WEIGHT
OVERLAP_ID = np.uint16(65535)


def contact_parser(*, cache_help="Reuse sparse contact masks computed for this segmentation") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Recreate CTransformer's contact-voxel masks from an integer-labeled "
            "SegCell NIfTI and export them for inspection in glTF."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("segmentation", type=Path, help="3D integer-labeled SegCell NIfTI")
    parser.add_argument("output", type=Path, help="Output folder")
    parser.add_argument('--progress-file', type=Path, help='Atomic JSON contact-export progress')
    parser.add_argument('--contact-cache', type=Path, help=cache_help)
    parser.add_argument(
        "--spacing-um",
        type=float,
        nargs=3,
        default=DEFAULT_SPACING_UM,
        metavar=("I", "J", "K"),
        help="Voxel spacing in micrometers in NIfTI array order",
    )
    parser.add_argument(
        "--orientation-matrix",
        type=float,
        nargs=9,
        default=DEFAULT_ORIENTATION,
        metavar=("M11", "M12", "M13", "M21", "M22", "M23", "M31", "M32", "M33"),
        help="Row-major 3x3 transform from centered physical IJK to glTF XYZ",
    )
    parser.add_argument(
        "--names-csv",
        type=Path,
        help="Optional CSV with SegmentationLabel and ReferenceName (or CellName) columns",
    )
    parser.add_argument(
        "--surface-level",
        type=float,
        default=0.5,
        help="Marching-cubes isovalue used for the pair meshes",
    )
    parser.add_argument(
        "--no-center",
        action="store_true",
        help="Keep voxel coordinates relative to the volume origin in the glTF",
    )
    return parser


def load_labels(path: Path) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError("Expected a 3D NIfTI segmentation, got shape {}".format(image.shape))
    labels = np.asanyarray(image.dataobj)
    if not np.issubdtype(labels.dtype, np.integer):
        if not np.isfinite(labels).all() or not np.array_equal(labels, np.floor(labels)):
            raise ValueError("SegCell data must contain finite integer labels")
        labels = labels.astype(np.int32)
    if np.any(labels < 0):
        raise ValueError("SegCell labels must be non-negative")
    if not np.any(labels > 0):
        raise ValueError("At least one positive cell label is required")
    return image, labels


def read_names(path: Path | None) -> dict[int, str]:
    if path is None:
        return {}
    names: dict[int, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "SegmentationLabel" not in reader.fieldnames:
            raise ValueError("Names CSV must have a SegmentationLabel column")
        name_column = next(
            (column for column in ("ReferenceName", "CellName") if column in reader.fieldnames),
            None,
        )
        if name_column is None:
            raise ValueError("Names CSV must have a ReferenceName or CellName column")
        for row in reader:
            value = (row.get(name_column) or "").strip()
            if value:
                names[int(row["SegmentationLabel"])] = value
    return names


def contact_color(index: int) -> np.ndarray:
    hue = (index * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.78, 0.96)
    return np.asarray([round(red * 255), round(green * 255), round(blue * 255), 255], dtype=np.uint8)


def mask_mesh(
    mask: np.ndarray,
    shape: tuple[int, int, int],
    spacing: np.ndarray,
    orientation: np.ndarray,
    center_volume: bool,
    surface_level: float,
) -> trimesh.Trimesh:
    slices = ndimage.find_objects(mask.astype(np.uint8), max_label=1)[0]
    crop = mask[slices]
    padded = np.pad(crop.astype(np.uint8), 1, mode="constant", constant_values=0)
    vertices, faces, _, _ = marching_cubes(
        padded, level=surface_level, allow_degenerate=False
    )
    crop_origin = np.asarray([axis.start for axis in slices], dtype=np.float64)
    vertices = vertices - 1.0 + crop_origin
    center = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    if not center_volume:
        center = np.zeros(3, dtype=np.float64)
    output_vertices = ((vertices - center) * spacing) @ orientation.T
    if np.linalg.det(orientation) < 0:
        faces = faces[:, ::-1]
    return trimesh.Trimesh(vertices=output_vertices, faces=faces, process=False)


def write_nifti_mask(mask: np.ndarray, reference: nib.spatialimages.SpatialImage, path: Path) -> None:
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    image = nib.Nifti1Image(mask.astype(np.uint8), reference.affine, header=header)
    image.set_qform(reference.get_qform(), code=int(reference.header["qform_code"]))
    image.set_sform(reference.get_sform(), code=int(reference.header["sform_code"]))
    nib.save(image, str(path))


def export(args: argparse.Namespace, progress=None, *, segmentation_data=None) -> dict[str, Any]:
    input_path = args.segmentation.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError("SegCell NIfTI does not exist: {}".format(input_path))
    if args.names_csv is not None and not args.names_csv.is_file():
        raise FileNotFoundError("Names CSV does not exist: {}".format(args.names_csv))
    if args.contact_cache is not None and not args.contact_cache.is_file():
        raise FileNotFoundError("Contact mask cache does not exist: {}".format(args.contact_cache))

    spacing = np.asarray(args.spacing_um, dtype=np.float64)
    orientation = np.asarray(args.orientation_matrix, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("--spacing-um must contain three positive finite values")
    if not np.isfinite(orientation).all() or abs(float(np.linalg.det(orientation))) < 1e-10:
        raise ValueError("--orientation-matrix must be finite and invertible")
    if not 0.0 < args.surface_level < 1.0:
        raise ValueError("--surface-level must be between 0 and 1")

    reference, labels = segmentation_data if segmentation_data is not None else load_labels(input_path)
    names = read_names(args.names_csv)
    shell = None
    cached_indices = None
    if args.contact_cache is not None:
        if progress:
            progress.update(stage='loading_contact_cache', percent=50)
        accepted_pairs, pair_offsets, cached_indices = load_contact_cache(
            args.contact_cache, labels.shape, segmentation_checksum(input_path))
    else:
        if progress:
            progress.update(stage='building_contact_shell', percent=0)
        shell = build_contact_shell(labels)
        if progress:
            progress.update(stage='finding_contact_pairs', percent=10)
        accepted_pairs = find_contact_pairs(labels, shell, progress)
        pair_offsets = None
    if len(accepted_pairs) >= int(OVERLAP_ID):
        raise ValueError("Too many contact pairs for the composite contact ID volume")

    output.mkdir(parents=True, exist_ok=True)
    mask_dir = output / "pair_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    pair_id_volume = np.zeros(labels.shape, dtype=np.uint16)
    contact_union = np.zeros(labels.shape, dtype=bool)
    contact_multiplicity = np.zeros(labels.shape, dtype=np.uint16)
    scene = trimesh.Scene()
    pair_records = []
    if progress:
        progress.update(stage='exporting_contact_meshes', percent=50,
                        pairs_done=0, pairs_total=len(accepted_pairs))

    for pair_index, (label_a, label_b) in enumerate(accepted_pairs):
        label_a = int(label_a)
        label_b = int(label_b)
        if cached_indices is not None:
            start, end = pair_offsets[pair_index:pair_index + 2]
            flat_indices = cached_indices[start:end]
            voxel_count = len(flat_indices)
            mask = np.zeros(labels.shape, dtype=bool)
            mask.flat[flat_indices] = True
        else:
            mask, voxel_count = pair_contact_mask(labels, shell, int(label_a), int(label_b))
            if voxel_count <= 2:
                continue
        pair_id = len(pair_records) + 1
        contact_multiplicity[mask] += 1
        unique = mask & (pair_id_volume == 0)
        pair_id_volume[unique] = pair_id
        pair_id_volume[mask & ~unique] = OVERLAP_ID
        contact_union |= mask

        name_a = names.get(label_a, "")
        name_b = names.get(label_b, "")
        pair_name = "{}-{}".format(name_a or "label{}".format(label_a), name_b or "label{}".format(label_b))
        node_name = "Contact {} [labels {}-{}]".format(pair_name, label_a, label_b)
        mask_file = "pair_masks/contact_{:03d}_{}_{}.nii.gz".format(pair_id, label_a, label_b)
        write_nifti_mask(mask, reference, output / mask_file)

        mesh = mask_mesh(
            mask,
            labels.shape,
            spacing,
            orientation,
            not args.no_center,
            args.surface_level,
        )
        mesh.visual.vertex_colors = np.tile(contact_color(pair_id - 1), (len(mesh.vertices), 1))
        mesh.metadata.update(
            {
                "contactPairId": pair_id,
                "labelA": label_a,
                "nameA": name_a,
                "labelB": label_b,
                "nameB": name_b,
                "contactVoxelCount": voxel_count,
                "approximateContactAreaUm2": voxel_count * CONTACT_WEIGHT * spacing[0] * spacing[1],
            }
        )
        scene.add_geometry(mesh, node_name=node_name, geom_name=node_name, metadata=mesh.metadata)
        pair_records.append(
            {
                "pairId": pair_id,
                "labelA": label_a,
                "nameA": name_a,
                "labelB": label_b,
                "nameB": name_b,
                "nodeName": node_name,
                "contactVoxels": voxel_count,
                "approximateContactAreaUm2": voxel_count * CONTACT_WEIGHT * spacing[0] * spacing[1],
                "maskFile": mask_file,
            }
        )
        if progress:
            progress.update(stage='exporting_contact_meshes',
                            percent=50+40*(pair_index+1)//max(1, len(accepted_pairs)),
                            pairs_done=pair_index+1, pairs_total=len(accepted_pairs))

    if progress:
        progress.update(stage='writing_contact_volumes', percent=90)
    overlap = contact_multiplicity > 1
    pair_id_volume[overlap] = OVERLAP_ID
    write_nifti_mask(contact_union, reference, output / "contact_voxels_union.nii.gz")
    write_nifti_mask(overlap, reference, output / "overlapping_contact_voxels.nii.gz")
    pair_id_image = nib.Nifti1Image(pair_id_volume, reference.affine, reference.header.copy())
    pair_id_image.header.set_data_dtype(np.uint16)
    pair_id_image.set_qform(reference.get_qform(), code=int(reference.header["qform_code"]))
    pair_id_image.set_sform(reference.get_sform(), code=int(reference.header["sform_code"]))
    nib.save(pair_id_image, str(output / "contact_pair_ids.nii.gz"))

    csv_path = output / "contact_pairs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=['pairId', 'labelA', 'nameA', 'labelB', 'nameB',
                                                'nodeName', 'contactVoxels', 'approximateContactAreaUm2', 'maskFile'])
        writer.writeheader()
        writer.writerows(pair_records)
    (output / "contact_pairs.json").write_text(json.dumps(pair_records, indent=2) + "\n", encoding="utf-8")

    scene.metadata.update(
        {
            "inputFile": str(input_path),
            "contactPairCount": len(pair_records),
            "inputShapeIJK": list(labels.shape),
            "voxelSpacingUmIJK": spacing.tolist(),
            "orientationMatrix": orientation.tolist(),
            "contactWeight": CONTACT_WEIGHT,
            "pairIdVolumeOverlapValue": int(OVERLAP_ID),
        }
    )
    gltf_files = trimesh.exchange.gltf.export_gltf(
        scene, merge_buffers=True, embed_buffers=True, include_normals=True
    )
    (output / "contacts.gltf").write_bytes(gltf_files["model.gltf"])
    info = {
        "inputFile": str(input_path),
        "inputShapeIJK": list(labels.shape),
        "voxelSpacingUmIJK": spacing.tolist(),
        "orientationMatrix": orientation.tolist(),
        "centerVolume": not args.no_center,
        "contactPairCount": len(pair_records),
        "contactVoxelUnionCount": int(np.count_nonzero(contact_union)),
        "overlappingContactVoxelCount": int(np.count_nonzero(overlap)),
        "overlapId": int(OVERLAP_ID),
        "contactAreaConvention": "contactVoxels * 1.2031 * spacingI * spacingJ",
        "gltf": "contacts.gltf",
        "pairMasksDirectory": "pair_masks",
        "pairIndexCsv": "contact_pairs.csv",
    }
    (output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def run_cli(args, operation) -> int:
    """Report a single contact operation through the CLI and its progress file."""
    progress = None
    try:
        if args.progress_file:
            path = args.progress_file.resolve()
            if (path == args.segmentation.resolve() or (args.names_csv and path == args.names_csv.resolve())
                    or (args.contact_cache and path == args.contact_cache.resolve())
                    or path == args.output.resolve() or args.output.resolve() in path.parents):
                raise ValueError('Progress requires a path separate from the inputs and export directory')
            progress = StageProgress(args.progress_file)
        info = operation(args, progress)
        if progress:
            progress.update(status='completed', stage='done', percent=100)
    except (OSError, ValueError, RuntimeError, nib.filebasedimages.ImageFileError) as error:
        if progress:
            progress.update(status='failed', error=str(error))
        print("Contact export failed: {}".format(error), flush=True)
        return 1
    print(
        "Wrote {} contact meshes ({} unique contact voxels, {} overlapping voxels) to {}".format(
            info["contactPairCount"],
            info["contactVoxelUnionCount"],
            info["overlappingContactVoxelCount"],
            args.output.expanduser().resolve(),
        ),
        flush=True,
    )
    return 0


def main() -> int:
    return run_cli(contact_parser().parse_args(), export)


if __name__ == "__main__":
    raise SystemExit(main())
