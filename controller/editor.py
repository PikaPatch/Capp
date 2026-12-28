"""Local job-ID lookup, model downloads and cell corrections for CWap."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .correction_pipeline import load_cell_names
from .files import read_json, write_json
from .store import CAPP, DATA, job_dir, lock


router = APIRouter(prefix="/editor/jobs", tags=["Cell editor"])


class CorrectionRequest(BaseModel):
    remove_labels: list[int] = Field(min_length=1)


def editor_job(job_id: str, request: Request) -> Path:
    # Editor1 supports opening a local result by UUID, including jobs from the CLI.
    if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "Job-ID editing is available on the local machine.")
    try:
        job = job_dir(job_id)
    except ValueError as error:
        raise HTTPException(422, "Job ID must be a UUID.") from error
    if not job.is_dir():
        raise HTTPException(404, "Job was not found.")
    return job


def require_file(path: Path, message: str) -> Path:
    if not path.is_file():
        raise HTTPException(404, message)
    return path


def optional_json(path: Path, fallback):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return fallback


def cell_names(nifti: Path, output: Path) -> dict[int, str]:
    cells = optional_json(output / "cells.json", [])
    if isinstance(cells, dict):
        cells = cells.get("cells", [])
    names = load_cell_names(nifti)
    for cell in cells:
        try:
            names[int(cell["segmentationLabel"])] = str(cell["name"])
        except (KeyError, TypeError, ValueError):
            continue
    for cell in optional_json(output / "gltf/locations.json", []):
        try:
            label = int(cell["segmentationLabel"])
            if not names.get(label) or names[label].startswith("Cell "):
                names[label] = str(cell["name"])
        except (KeyError, TypeError, ValueError):
            continue
    return names


def correction_path(job: Path) -> Path:
    return job / "output/Editor1/correction.json"


def check_runner(job: Path) -> dict:
    """Check the active process while holding the job's correction lock."""
    path = correction_path(job)
    state = optional_json(path, {"status": "idle"})
    if state["status"] == "running":
        try:
            os.kill(int(state.get("pid")), 0)
        except (TypeError, ValueError, ProcessLookupError):
            # The runner may have finished after the first read.
            latest = read_json(path)
            if latest["status"] != "running":
                return latest
            state.update(status="failed", stage="interrupted",
                         error="Correction process stopped before completion.")
            write_json(path, state)
    return state


def correction_status(job: Path) -> dict:
    state = optional_json(correction_path(job), {"status": "idle"})
    if state["status"] != "running":
        return state
    with lock(job, "correction"):
        return check_runner(job)


def model_file(job: Path, corrected: bool = False) -> Path:
    folder = "gltf.Cor" if corrected else "gltf"
    return require_file(job / "output" / folder / "aligned.gltf", "Cell model was not found.")


@router.get("/{job_id}")
def get_job(original: bool = False, job: Path = Depends(editor_job)):
    import nibabel as nib
    import numpy as np

    output = job / "output"
    correction = correction_status(job)
    corrected = not original and correction["status"] == "completed"
    nifti = require_file(
        output / ("segCell.Cor.nii.gz" if corrected else "segCell.nii.gz"),
        "Job segmentation was not found.",
    )
    model = model_file(job, corrected)
    image = nib.load(str(nifti))
    if len(image.shape) != 3:
        raise HTTPException(422, "Job segmentation is not a 3D NIfTI volume.")
    values, counts = np.unique(np.asanyarray(image.dataobj), return_counts=True)
    names = cell_names(nifti, output)
    labels = [
        {"label": int(label), "name": names.get(int(label), f"Cell {int(label)}"),
         "voxelCount": int(count)}
        for label, count in zip(values, counts)
        if label > 0
    ]
    model_info = optional_json(model.parent / "model_info.json", {})
    job_info = optional_json(job / "metadata/job.json", {})
    return {
        "jobId": job.name,
        "sample": model_info.get("sample") or job_info.get("sample") or "CWap sample",
        "timepoint": model_info.get("timepoint"),
        "method": model_info.get("method") or job_info.get("method") or "Segmentation",
        "cellCount": len(labels),
        "labels": labels,
        "correction": correction,
    }


@router.get("/{job_id}/model")
def get_model(job: Path = Depends(editor_job)):
    return FileResponse(model_file(job), media_type="model/gltf+json", filename="aligned.gltf")


@router.get("/{job_id}/corrected-model")
def get_corrected_model(job: Path = Depends(editor_job)):
    return FileResponse(model_file(job, corrected=True), media_type="model/gltf+json",
                        filename="aligned.Cor.gltf", headers={"Cache-Control": "no-store"})


@router.get("/{job_id}/corrected-nifti")
def download_corrected_nifti(job: Path = Depends(editor_job)):
    path = require_file(job / "output/segCell.Cor.nii.gz", "Corrected NIfTI is not ready.")
    return FileResponse(path, media_type="application/gzip", filename=path.name,
                        headers={"Cache-Control": "no-store"})


@router.get("/{job_id}/correction")
def get_correction(job: Path = Depends(editor_job)):
    return correction_status(job)


@router.post("/{job_id}/correction", status_code=202)
def start_correction(request: CorrectionRequest, background: BackgroundTasks,
                     job: Path = Depends(editor_job)):
    import nibabel as nib
    import numpy as np

    output = job / "output"
    nifti = require_file(output / "segCell.nii.gz", "Job segmentation was not found.")
    model_file(job)
    volume = np.asanyarray(nib.load(str(nifti)).dataobj)
    available = {int(label) for label in np.unique(volume) if label > 0}
    requested = set(request.remove_labels)
    if requested - available:
        raise HTTPException(422, "One or more selected labels are absent from this segmentation.")
    if requested == available:
        raise HTTPException(422, "At least one cell label must remain in the corrected model.")

    with lock(job, "correction"):
        if check_runner(job)["status"] == "running":
            raise HTTPException(409, "A correction is already running for this job.")
        operation_id = str(uuid4())
        operation_dir = output / "Editor1/runs" / operation_id
        operation_dir.mkdir(parents=True)
        state = {
            "operationId": operation_id,
            "status": "running",
            "stage": "queued",
            "stageLabel": "Starting correction",
            "percent": 2,
            "removeLabels": sorted(requested),
            "removedCellCount": len(requested),
            "remainingCellCount": len(available) - len(requested),
        }
        try:
            with (operation_dir / "correction.log").open("ab") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "controller.correction_pipeline",
                     "--job-id", job.name, "--operation-id", operation_id],
                    cwd=CAPP, env={**os.environ, "CAPP_DATA": str(DATA)},
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as error:
            state.update(status="failed", stage="launch", error=str(error))
            write_json(correction_path(job), state)
            raise HTTPException(500, "Could not start niiFilter correction.") from error
        background.add_task(process.wait)
        state["pid"] = process.pid
        write_json(correction_path(job), state)
    return state
