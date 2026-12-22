#!/usr/bin/env python3
"""Calculate physical cell-contact areas from a CMap SegCell NIfTI and trace CSV."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
CMAP = ROOT / "CMap"
CMAP_PYTHON = CMAP / ".venv/bin/python"

if __name__ == "__main__" and CMAP_PYTHON.is_file() and Path(sys.prefix) != CMAP / ".venv":
    os.execv(str(CMAP_PYTHON), [str(CMAP_PYTHON), __file__, *sys.argv[1:]])

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes, mesh_surface_area


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("segmentation", type=Path, help="Integer-labeled segCell.nii.gz")
    parser.add_argument("tracing_csv", type=Path, help="Tracing CSV with cell,time,x,y,z columns")
    parser.add_argument("output_dir", type=Path, help="Directory for contact_areas.csv and summary.json")
    parser.add_argument("--timepoint", type=int, help="Timepoint to analyze, inferred from NIfTI metadata or CSV")
    parser.add_argument(
        "--source-shape",
        type=int,
        nargs=3,
        metavar=("HEIGHT", "WIDTH", "PLANES"),
        help="Original TIFF stack shape, needed only when label-name metadata is absent",
    )
    parser.add_argument(
        "--spacing-um",
        type=float,
        nargs=3,
        metavar=("I", "J", "K"),
        help="Override voxel-axis spacing in micrometers when NIfTI spatial units are unknown",
    )
    parser.add_argument(
        "--progress-file",
        type=Path,
        help="Write atomic stage and pair-count progress JSON for a calling pipeline",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_metadata(image: nib.spatialimages.SpatialImage) -> dict[str, Any]:
    for extension in image.header.extensions:
        try:
            content = extension.get_content()
            if isinstance(content, bytes):
                content = content.decode("utf-8")
            value = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return {}


def load_labels(path: Path) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D segmentation, found shape {image.shape}.")
    labels = np.asanyarray(image.dataobj)
    if not np.issubdtype(labels.dtype, np.integer):
        if not np.isfinite(labels).all() or not np.array_equal(labels, np.floor(labels)):
            raise ValueError("Segmentation voxels must contain finite integer labels.")
        labels = labels.astype(np.int64)
    if np.any(labels < 0):
        raise ValueError("Segmentation labels must be non-negative.")
    if not np.any(labels > 0):
        raise ValueError("Segmentation contains no positive cell labels.")
    return image, labels


def read_trace(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"cell", "time", "x", "y", "z"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            missing = ", ".join(sorted(required - set(reader.fieldnames or ())))
            raise ValueError(f"Tracing CSV must include cell,time,x,y,z columns. Missing: {missing}.")
        records = []
        for row_number, row in enumerate(reader, start=2):
            name = (row.get("cell") or "").strip()
            if not name:
                raise ValueError(f"Tracing CSV row {row_number} has an empty cell name.")
            try:
                time_value = float(row["time"])
                coords = tuple(float(row[axis]) for axis in ("x", "y", "z"))
            except (TypeError, ValueError):
                raise ValueError(f"Tracing CSV row {row_number} has invalid time or coordinates.")
            if not np.isfinite((time_value, *coords)).all() or not time_value.is_integer():
                raise ValueError(f"Tracing CSV row {row_number} has non-finite values or non-integer time.")
            records.append({"cell": name, "time": int(time_value), "x": coords[0], "y": coords[1], "z": coords[2]})
    if not records:
        raise ValueError("Tracing CSV contains no data rows.")
    return records


def choose_timepoint(
    records: list[dict[str, Any]], metadata: dict[str, Any], requested: int | None
) -> int:
    trace_times = {row["time"] for row in records}
    metadata_time = metadata.get("timepoint")
    if requested is not None:
        if metadata_time is not None and int(metadata_time) != requested:
            raise ValueError(f"Requested timepoint {requested} does not match NIfTI metadata {metadata_time}.")
        selected = requested
    elif metadata_time is not None:
        selected = int(metadata_time)
    elif len(trace_times) == 1:
        selected = next(iter(trace_times))
    else:
        raise ValueError("Tracing CSV contains multiple timepoints. Select one with --timepoint.")
    if selected not in trace_times:
        raise ValueError(f"Tracing CSV has no rows for timepoint {selected}.")
    return selected


def source_shape_for(
    metadata: dict[str, Any], requested: tuple[int, int, int] | None, names_available: bool
) -> tuple[int, int, int] | None:
    value = metadata.get("sourceShape")
    if value is not None:
        stored = tuple(int(part) for part in value)
        if len(stored) != 3 or min(stored) <= 0:
            raise ValueError("NIfTI sourceShape metadata must contain three positive dimensions.")
        if requested is not None and tuple(requested) != stored:
            raise ValueError(f"--source-shape {requested} conflicts with NIfTI sourceShape {stored}.")
        return stored
    if requested is not None:
        if min(requested) <= 0:
            raise ValueError("--source-shape dimensions must be positive.")
        return tuple(requested)
    if names_available:
        return None
    raise ValueError("No label-name mapping or sourceShape metadata was found. Supply --source-shape HEIGHT WIDTH PLANES.")


def name_labels(
    records: list[dict[str, Any]],
    timepoint: int,
    labels: np.ndarray,
    metadata: dict[str, Any],
    source_shape: tuple[int, int, int] | None,
) -> tuple[dict[int, str], list[str]]:
    warnings: list[str] = []
    names_by_label: dict[int, str] = {}
    raw_names = metadata.get("cellNames", {})
    if isinstance(raw_names, dict):
        for key, value in raw_names.items():
            try:
                label = int(key)
            except (TypeError, ValueError):
                warnings.append(f"Ignoring invalid cellNames label key {key!r} in NIfTI metadata.")
                continue
            if label > 0 and isinstance(value, str) and value.strip():
                names_by_label[label] = value.strip()

    selected = [row for row in records if row["time"] == timepoint]
    trace_names = [row["cell"] for row in selected]
    if len(set(trace_names)) != len(trace_names):
        raise ValueError(f"Tracing CSV has duplicate cell names at timepoint {timepoint}.")
    inverse = {name: label for label, name in names_by_label.items()}
    if len(inverse) != len(names_by_label):
        raise ValueError("NIfTI cellNames metadata assigns the same name to multiple labels.")

    if source_shape is not None:
        height, width, planes = source_shape
        grid_i, grid_j, grid_k = labels.shape
        for row in selected:
            if not (0 <= row["x"] < width and 0 <= row["y"] < height and 1 <= row["z"] <= planes):
                raise ValueError(f"{row['cell']}: trace coordinates are outside sourceShape {source_shape}.")
            point = (
                int(row["y"] * grid_i / height),
                int(row["x"] * grid_j / width),
                min(grid_k - 1, grid_k - int(row["z"] * grid_k / planes)),
            )
            label = int(labels[point])
            if label and row["cell"] not in inverse:
                names_by_label.setdefault(label, row["cell"])
                inverse[row["cell"]] = label
            elif label and inverse.get(row["cell"]) != label:
                warnings.append(
                    f"Trace seed for {row['cell']} lands in label {label}, while NIfTI metadata maps it to {inverse.get(row['cell'])}."
                )
            elif not label and row["cell"] not in inverse:
                warnings.append(f"Trace seed for {row['cell']} maps to background; its label name is unresolved.")
    else:
        missing = sorted(set(trace_names) - set(inverse))
        if missing:
            warnings.append("Names absent from NIfTI cellNames metadata: " + ", ".join(missing))

    present = set(int(value) for value in np.unique(labels) if value != 0)
    absent = sorted(set(names_by_label) - present)
    if absent:
        warnings.append(f"NIfTI metadata contains {len(absent)} cell names whose labels are absent from the segmentation.")
    return names_by_label, warnings


def physical_linear_transform(
    image: nib.spatialimages.SpatialImage, override_um: tuple[float, float, float] | None
) -> tuple[np.ndarray, list[float], str]:
    linear = np.asarray(image.affine[:3, :3], dtype=np.float64)
    if not np.isfinite(linear).all() or abs(float(np.linalg.det(linear))) < 1e-12:
        raise ValueError("NIfTI affine has an invalid or singular spatial transform.")
    axis_norms = np.linalg.norm(linear, axis=0)
    if not np.isfinite(axis_norms).all() or np.any(axis_norms <= 0):
        raise ValueError("NIfTI affine has invalid voxel-axis spacing.")
    if override_um is not None:
        requested = np.asarray(override_um, dtype=np.float64)
        if not np.isfinite(requested).all() or np.any(requested <= 0):
            raise ValueError("--spacing-um requires three positive, finite values.")
        physical = linear / axis_norms * requested
        return physical, requested.tolist(), "--spacing-um"

    unit, _ = image.header.get_xyzt_units()
    factors = {"micron": 1.0, "mm": 1000.0, "meter": 1_000_000.0}
    if unit not in factors:
        raise ValueError(f"NIfTI spatial unit is {unit!r}. Pass --spacing-um I J K to specify micrometers.")
    factor = factors[unit]
    physical = linear * factor
    return physical, (axis_norms * factor).tolist(), f"NIfTI header ({unit})"


def find_contact_pairs(
    labels: np.ndarray,
) -> tuple[list[tuple[int, int]], list[float], np.ndarray, np.ndarray, list[tuple[slice, ...] | None]]:
    sys.path.insert(0, str(CMAP))
    from utils.ProcessLib import get_contact_area

    # The helper indexes a 3x3x3 neighborhood around each boundary voxel.
    # Padding makes that neighborhood valid even when cells reach a volume edge.
    padded = np.pad(labels, 1, mode="constant", constant_values=0)
    pairs, voxel_areas = get_contact_area(padded)
    occupied = padded != 0
    boundary = (~occupied) & ndimage.binary_dilation(occupied)
    bounds = ndimage.find_objects(padded, max_label=int(padded.max()))
    return (
        [(int(a), int(b)) for a, b in pairs],
        [float(area) for area in voxel_areas],
        padded,
        boundary,
        bounds,
    )


def physical_contact_area(
    padded_labels: np.ndarray,
    boundary: np.ndarray,
    label_bounds: list[tuple[slice, ...] | None],
    pair: tuple[int, int],
    physical_transform: np.ndarray,
) -> float:
    first_bounds = label_bounds[pair[0] - 1]
    second_bounds = label_bounds[pair[1] - 1]
    if first_bounds is None or second_bounds is None:
        return 0.0
    lower = np.maximum(
        np.asarray([min(first.start, second.start) for first, second in zip(first_bounds, second_bounds)]) - 2,
        0,
    )
    upper = np.minimum(
        np.asarray([max(first.stop, second.stop) for first, second in zip(first_bounds, second_bounds)]) + 2,
        np.asarray(padded_labels.shape),
    )
    crop_slices = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))
    local_labels = padded_labels[crop_slices]
    local_boundary = boundary[crop_slices]
    contact = (
        local_boundary
        & ndimage.binary_dilation(local_labels == pair[0])
        & ndimage.binary_dilation(local_labels == pair[1])
    )
    coordinates = np.argwhere(contact)
    if not len(coordinates):
        return 0.0
    lower = np.maximum(coordinates.min(axis=0) - 1, 0)
    upper = np.minimum(coordinates.max(axis=0) + 2, np.asarray(contact.shape))
    crop_slices = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))
    padded_contact = np.pad(contact[crop_slices].astype(np.uint8), 1, mode="constant")
    vertices, faces, _, _ = marching_cubes(padded_contact, level=0.5, allow_degenerate=False)
    vertices_physical = vertices @ physical_transform.T
    return float(mesh_surface_area(vertices_physical, faces) / 2.0)


def write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("LabelA", "CellA", "LabelB", "CellB", "ContactAreaUm2", "ContactAreaVoxelUnits"),
        )
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def run(args: argparse.Namespace, summary_path: Path) -> dict[str, Any]:
    segmentation = args.segmentation.expanduser().resolve()
    tracing_csv = args.tracing_csv.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not segmentation.is_file():
        raise FileNotFoundError(f"Segmentation does not exist: {segmentation}")
    if not tracing_csv.is_file():
        raise FileNotFoundError(f"Tracing CSV does not exist: {tracing_csv}")
    if segmentation == tracing_csv:
        raise ValueError("Segmentation and tracing CSV must be separate files.")
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    summary: dict[str, Any] = {
        "schemaVersion": 1,
        "status": "running",
        "stage": "loading_inputs",
        "startedAt": utc_now(),
        "inputs": {
            "segmentation": {"path": str(segmentation), "sha256": sha256(segmentation)},
            "tracingCsv": {"path": str(tracing_csv), "sha256": sha256(tracing_csv)},
        },
        "options": {
            "requestedTimepoint": args.timepoint,
            "sourceShapeOverride": list(args.source_shape) if args.source_shape else None,
            "spacingUmOverrideIJK": list(args.spacing_um) if args.spacing_um else None,
        },
        "outputs": {},
        "warnings": [],
    }
    atomic_json(summary_path, summary)

    def update_progress(stage: str, percent: int, status: str = "running", **details: Any) -> None:
        if args.progress_file:
            atomic_json(args.progress_file, {
                "status": status,
                "stage": stage,
                "percent": percent,
                **details,
            })

    update_progress("loading_inputs", 0)

    image, labels = load_labels(segmentation)
    metadata = read_metadata(image)
    records = read_trace(tracing_csv)
    timepoint = choose_timepoint(records, metadata, args.timepoint)
    raw_cell_names = metadata.get("cellNames", {})
    names_available = isinstance(raw_cell_names, dict) and bool(raw_cell_names)
    source_shape = source_shape_for(metadata, tuple(args.source_shape) if args.source_shape else None, names_available)
    names_by_label, warnings = name_labels(records, timepoint, labels, metadata, source_shape)
    physical_transform, spacing_um, spacing_source = physical_linear_transform(
        image, tuple(args.spacing_um) if args.spacing_um else None
    )
    summary.update(
        stage="finding_contact_pairs",
        timepoint=timepoint,
        segmentationShapeIJK=list(labels.shape),
        positiveLabelCount=int(len(np.unique(labels)) - 1),
        traceRowCount=len(records),
        selectedTraceRowCount=sum(row["time"] == timepoint for row in records),
        sourceShape=source_shape,
        voxelSpacingUmIJK=spacing_um,
        spacingSource=spacing_source,
        physicalVoxelBasisUmIJK=physical_transform.tolist(),
        nameMappingSource=("NIfTI cellNames metadata" if names_available else "tracing coordinates projected to segmentation grid"),
        contactMethod="CMap.utils.ProcessLib.get_contact_area plus affine-transformed marching-cubes surface area",
        contactAreaUnits="um^2",
        minimumContactMaskVoxels=5,
        meshAreaDivisionFactor=2,
        warnings=warnings,
    )
    atomic_json(summary_path, summary)
    update_progress("finding_contact_pairs", 15)

    print("[finding_contact_pairs] Running CMap contact-area helper", flush=True)
    pairs, voxel_areas, padded_labels, boundary, label_bounds = find_contact_pairs(labels)
    table_rows = []
    summary["stage"] = "measuring_contact_areas"
    summary["contactPairCount"] = len(pairs)
    summary["pairsDone"] = 0
    summary["pairsTotal"] = len(pairs)
    atomic_json(summary_path, summary)
    update_progress("measuring_contact_areas", 30, pairs_done=0, pairs_total=len(pairs))
    print(f"[measuring_contact_areas] Measuring {len(pairs)} contact pairs", flush=True)
    report_interval = max(1, len(pairs) // 20)
    for index, ((label_a, label_b), voxel_area) in enumerate(zip(pairs, voxel_areas), start=1):
        area_um2 = physical_contact_area(
            padded_labels, boundary, label_bounds, (label_a, label_b), physical_transform
        )
        table_rows.append(
            {
                "LabelA": label_a,
                "CellA": names_by_label.get(label_a, f"label_{label_a}"),
                "LabelB": label_b,
                "CellB": names_by_label.get(label_b, f"label_{label_b}"),
                "ContactAreaUm2": f"{area_um2:.10g}",
                "ContactAreaVoxelUnits": f"{voxel_area:.10g}",
            }
        )
        if index % report_interval == 0 or index == len(pairs):
            summary["pairsDone"] = index
            atomic_json(summary_path, summary)
            update_progress(
                "measuring_contact_areas",
                30 + int(65 * index / max(1, len(pairs))),
                pairs_done=index,
                pairs_total=len(pairs),
            )
            print(f"[measuring_contact_areas] {index}/{len(pairs)} pairs", flush=True)

    table_path = output_dir / "contact_areas.csv"
    write_table(table_path, table_rows)
    summary.update(
        status="completed",
        stage="done",
        completedAt=utc_now(),
        elapsedSeconds=round(time.monotonic() - started, 3),
        outputs={
            "contactAreasCsv": {"path": str(table_path), "sha256": sha256(table_path), "rows": len(table_rows)},
        },
    )
    atomic_json(summary_path, summary)
    update_progress("done", 100, status="completed", pairs_done=len(pairs), pairs_total=len(pairs))
    print(f"[done] Wrote {len(table_rows)} contact areas to {table_path}", flush=True)
    return summary


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().absolute()
    summary_path = output_dir / "summary.json"
    try:
        run(args, summary_path)
    except Exception as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        if summary_path.is_file():
            try:
                failed = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                failed = {}
        else:
            failed = {}
        failed.update(
            schemaVersion=1,
            status="failed",
            stage="error",
            failedAt=utc_now(),
            error=str(exc) or type(exc).__name__,
        )
        atomic_json(summary_path, failed)
        print(f"Contact-area run failed: {failed['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
