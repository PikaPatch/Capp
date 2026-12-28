# Running CMap, CTransformer, CShaper, and EmbSAM jobs with the Capp API

From the CWap directory, run `./Capp/serve.sh`. The launcher starts a loopback Redis server on port 6381, a single Celery worker, and the API on port 8011. The interactive API reference is at [localhost:8011/docs](http://127.0.0.1:8011/docs). Ctrl-C in the launch terminal stops the services it started.

The separate CWap frontend lives in `CWWWap/`. From the CWap directory, run `./CWWWap/serve.sh` and open `http://127.0.0.1:5175`. Its development server proxies `/api` requests to Capp. Scripts can call Capp directly on port 8011.

The local Editor1 page at `/editor1?jobid=<job-uuid>` uses Capp's loopback-only `/editor/jobs/{id}` routes. It opens a completed segmentation by job ID, including jobs created from the command line. The editor reads the original inventory with `?original=true`, loads `/model` or `/corrected-model`, and submits and polls `/correction`. The corrected volume is available at `/corrected-nifti`.

The controller and bundled post-processing tools use `Capp/.venv` and `Capp/requirements-controller.txt`. Run `Capp/setup.sh` to install those Python dependencies. Start Redis with `docker compose up -d redis`. Model inference still uses the separate CMap, CTransformer, CShaper, EmbSAM, and m2nGAN repositories and their model-specific environments.

## Submit a job

The multipart fields are `membrane` (TIFF ZIP) and `tracing` (CSV with `cell,time,x,y,z`) for CMap and EmbSAM. Set `method=CTransformer` or `method=CShaper` for a TIFF-only run. An EmbSAM upload may include `embsam_data_shape=I,J,K` and `embsam_device=auto|cpu|mps|cuda`. If the grid is omitted, Capp derives it from the inspected source shape and resolved spacing. `timepoint` is optional when Capp can identify exactly one timepoint from the TIFF names, or from the tracing CSV for timepoint-free TIFF names. Supply it when the ZIP contains multiple timepoints or the inputs do not identify one unambiguously. Supply `sample` for TIFF names without an embryo identifier. Each run must specify XY and Z spacing in micrometers, or opt into TIFF metadata independently for each axis with `xy_from_metadata=true` or `z_from_metadata=true`. User values take precedence for axes without those flags. The webpage requires XY input and defaults Z to 0.42 µm.

Replace the example paths with your TIFF ZIP and tracing CSV. The response contains the job ID and a job-specific bearer token. Keep the complete response private.

```sh
umask 077
curl --fail-with-body http://127.0.0.1:8011/jobs \
  -F membrane=@/path/to/membrane.zip \
  -F tracing=@/path/to/tracing.csv \
  -F xy_spacing_um=0.09 -F z_spacing_um=0.42
```

To submit CTransformer with the same API, omit `tracing` and add `method=CTransformer`.

```sh
curl --fail-with-body http://127.0.0.1:8011/jobs \
  -F membrane=@/path/to/membrane.zip \
  -F method=CTransformer -F xy_spacing_um=0.09 -F z_spacing_um=0.42
```

To submit CShaper, omit `tracing` and select `method=CShaper`. Capp runs membrane prediction and cell post-processing, then exports the validated cell glTF.

```sh
curl --fail-with-body http://127.0.0.1:8011/jobs \
  -F membrane=@/path/to/membrane.zip \
  -F method=CShaper -F timepoint=31 -F xy_spacing_um=0.42 -F z_spacing_um=0.42
```

For the same-origin webpage, keep the creation response in its session and poll once per second. A separately hosted frontend can proxy the API through its backend. The local server binds to the loopback interface. A copy of the token grants access to that job.

```js
async function watchJob(job, render) {
  const headers = { Authorization: `Bearer ${job.job_token}` };
  for (;;) {
    const response = await fetch(job.status_url, { headers, cache: "no-store" });
    if (!response.ok) throw new Error(`Job status request failed (${response.status})`);
    const state = await response.json();
    render(state);
    if (["waiting_for_input", "completed", "cancelled", "failed"].includes(state.status)) {
      return state;
    }
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}
```

## Status and artifacts

| Operation | Result |
|---|---|
| `POST /jobs` | Requires positive XY and Z values unless that axis sets `xy_from_metadata=true` or `z_from_metadata=true`. Returns HTTP 202 with `job_id`, `status_url`, and `job_token` after storing the uploads and queuing inspection. Repeating an upload creates a separate job. |
| `GET /jobs/{id}` | Latest segmentation snapshot. `stage` includes `metadata`, `cmap`, `ctransformer`, `cshaper`, and `gltf`. A completed CMap job includes independent `cmap_contacts` status. Completed CTransformer and CShaper jobs include independent `contacts` and `nuclei` statuses. |
| `GET /jobs/{id}/events?after=0-0&limit=100` | Ordered progress events. Pass the last returned event ID as the next exclusive cursor. |
| `POST /jobs/{id}/calibration` | For a waiting job with unavailable or inconsistent selected metadata, provide positive micrometer values for the fields listed in `required_input`. |
| `POST /jobs/{id}/retry` | Requeues the failed stage using the original upload checksums. |
| `POST /jobs/{id}/cancel` | Cancels queued, running, or waiting work. The worker checks for cancellation while polling subprocesses. |
| `POST /jobs/{id}/shape-descriptors` | Requests the separate, on-demand cell morphology CSV for a completed segmentation job. |
| `GET /jobs/{id}/shape-descriptors` | Polls morphology export status. |
| `POST /jobs/{id}/contacts` | Requests contact export for a completed CTransformer or CShaper job. |
| `GET /jobs/{id}/contacts` | Polls contact-export status and progress. |
| `POST /jobs/{id}/cmap-contacts` | Requests the separate, on-demand CMap contact-area CSV export. |
| `GET /jobs/{id}/cmap-contacts` | Polls CMap contact-area export status. |
| `POST /jobs/{id}/nuclei` | Requests m2nGAN pseudo-nuclei generation and nii2NucLoc for a completed CTransformer or CShaper job. |
| `GET /jobs/{id}/nuclei` | Polls pseudo-nuclei generation and nucleus-location status. |
| `GET /jobs/{id}/files/{artifact}` | Authenticated download. CMap artifact names are `nifti`, `gltf`, `locations`, `model_info`, `tiff_report`, `cmap_contact_areas`, and `cmap_contact_summary`. CTransformer and CShaper additionally provide `membrane`. Contact artifacts become available only after the separate contact export request completes. The report is also available while waiting for calibration. |
| `GET /jobs/{id}/files/pipeline_summary` | Downloads the audit JSON for the run, including queued or failed jobs. |

EmbSAM also provides `embsam_cells` and `embsam_geometry`. Its per-cell masks are preserved under `output/EmbSAM/result/`. The validated composite is `output/segCell.nii.gz` and proceeds through the same glTF export path as CMap. If masks overlap, shared voxels are assigned to the nearest traced cell coordinate. Missing trace coordinates use the mask centroid, and distance ties go to the lower label. The overlap rule and number of affected voxels are recorded in the geometry and run summary.

Every new job writes `output/pipeline_summary.json`. It records the chosen pipeline, input paths and SHA-256 checksums, requested and resolved parameters, spacing sources, command lines, named functions, stage statuses and durations, result counts, output checksums, and errors. It is updated as the job runs. A failed job retains its partial outputs and error details in this record. Download the summary with `GET /jobs/{id}/files/pipeline_summary`.

All job operations after creation require `Authorization: Bearer <job_token>`. Progress counts represent inspected TIFF files/pages, staged planes, cell labels, and exported cell meshes. Inspection occupies the first 10% of overall progress. CTransformer and CShaper segmentation and cell glTF export complete the main job.

CMap, CTransformer, and CShaper pass the resolved spacing to their runners with `--spacing-um XY Z`. Each axis uses the user value by default. Selecting TIFF metadata uses the measured value for only that axis. If selected metadata is unavailable or inconsistent, the job pauses so a user can supply a manual replacement. The generated network YAML contains model and resize settings, while acquisition spacing is passed to the runner as CLI arguments.

CTransformer uses `CTransformer/ckpts/CTransformer_model_epoch_50.pth` with the local `MDFNetBin` configuration. Its completed result contains the TIFF metadata CSV, membrane prediction, cell-label NIfTI and cell glTF.

CShaper uses the TensorFlow checkpoint in `CShaper/ModelCell/CShaper_50000.ckpt` and the installed DMapNet configuration. Capp prepares one calibrated membrane volume for the selected timepoint, runs membrane prediction and cell post-processing, then saves the cell labels and membrane prediction under `output/` before the normal glTF export stage.

For a completed CTransformer or CShaper job, call `POST /jobs/{id}/contacts`. Capp starts `Capp/tools/nii2Con/run_contacts.py` with the validated `output/segCell.nii.gz`. The runner uses `CTransformer/precompute_contact_masks.py` to build `output/contact_voxel_cache.npz` and reuses a valid cache for the same segmentation on retries. It then uses `Capp/tools/nii2Con/export_contacts.py` to generate the pair CSV and JSON, glTF and NIfTI masks. Capp verifies the results, packages the pair masks and publishes them under `output/contacts/`. Poll `GET /jobs/{id}/contacts` for progress across both steps. Use the same POST endpoint to retry a failed export.

After CMap segmentation and glTF export complete, call `POST /jobs/{id}/cmap-contacts`. Capp runs `Capp/tools/nii2ConCMap/run_contacts.py` on the validated `segCell.nii.gz` and submitted tracing CSV without rerunning CMap. Poll the independent status at `GET /jobs/{id}/cmap-contacts`. Download `contact_areas.csv` with the authenticated `cmap_contact_areas` artifact. The companion `summary.json` is available as `cmap_contact_summary` and records the selected timepoint, spacing source, warnings and checksums.

The standalone `run_ctransformer.py` command skips contact analysis by default. Supply `--contact-cache PATH` to explicitly request a cache during a standalone run.

The CTransformer or CShaper job's main `status` stays `completed` while optional contact export has its own `not_requested`, `queued`, `running`, `completed`, or `failed` state. Contact progress and failures do not restart segmentation or change the completed cell glTF results.

Pseudo-nuclei generation for CTransformer and CShaper starts on request with `POST /jobs/{id}/nuclei`. Capp follows the CellAtlasDemo workflow by building pseudo-nucleus markers from the validated `output/segCell.nii.gz`, resampling them to 1.6-voxel spacing, running m2nGAN with the checkpoint in `m2nGAN/ckpts/m2nCGAN/experiment_name/latest_net_G_A_pre.pth`, and resizing the prediction back onto the original cell-segmentation grid. Capp then runs `Capp/tools/nii2NucLoc/raw_nuc_to_csv.py`. Results are saved under `output/nuclei/` as `pseudoRawNuc.nii.gz`, `nuclei_locations.csv`, and `nuclei.gltf`. The glTF contains one surface per detected region, named by the CSV’s `NucleusID`, in the same coordinate system as the cell glTF. Download the model with `GET /jobs/{id}/files/nuclei_gltf`. For a completed result from the current m2nGAN workflow that predates mesh export, the nuclei endpoint uses the saved prediction.

Missing or conflicting metadata pauses the job only when metadata was selected for that axis. The affected fields appear under `required_input` and can be supplied manually. If TIFF pixels are anisotropic in X and Y, resample the images and tracing coordinates onto a square-pixel grid, then submit a new job. Invalid ZIPs, planes or traces produce a failed metadata stage with a diagnostic.

## On-demand shape descriptors

After a CMap, CTransformer, CShaper, or EmbSAM job completes, request shape descriptors with the API or the script below.
When the calculation finishes, download the CSV with `GET /jobs/{id}/files/shape_descriptors`. The worker uses Capp's
Python and the validated `output/segCell.nii.gz`. The CSV at `output/Morphology/shape_descriptors.csv`
contains one row per cell label with 12 shape descriptors, enclosed volume in µm³ (`VolumeUm3`)
and surface area in µm² (`SurfaceAreaUm2`). For a job with an older 12-descriptor table,
request the calculation again to generate the expanded CSV.

From the CWap directory, set `CAPP_JOB_TOKEN` to the job's bearer token and run:

```sh
Capp/.venv/bin/python Capp/request_shape_descriptors.py "$JOB_ID" --wait
```

Omit `--wait` to return immediately after queuing. The API also supports these authenticated requests:

| Method | Path | Result |
| --- | --- | --- |
| POST | `/jobs/{id}/shape-descriptors` | Starts or retries the calculation. Returns 202 while queued or running, 200 for an existing CSV, or 409 for an unfinished job. |
| GET | `/jobs/{id}/shape-descriptors` | Returns `not_requested`, `queued`, `running`, `completed`, or `failed`. |
| GET | `/jobs/{id}/files/shape_descriptors` | Downloads the completed CSV. |

The measurement status is also included in the completed job's status response. A measurement failure
can be retried independently through the API or script. Diagnostics are in
`logs/shape_descriptors.log`.

## Persistence and recovery

UUID job directories are created under `Data/` with owner-only access. `metadata/job.json` records input and artifact hashes, requested spacing, measured TIFF values, resolved spacing and its source, geometry, commands, and validation results. Stage logs and progress files are under `logs/` and `progress/`. Controller transitions also persist to `metadata/status.json`.

Redis uses DB 0 for Capp hashes/streams, DB 1 for the Celery broker and DB 2 for the result backend. Its append-only log and snapshots live under `Redis/runtime/`. Terminal Redis snapshots and streams expire after 30 days. Each stream retains approximately 2,048 recent events. Job artifacts remain on disk until the operator archives or deletes their job directories. The status endpoint can read the saved terminal snapshot after expiry.

The launcher runs recovery before starting the worker. To reconcile without restarting, run `(cd Capp && .venv/bin/python -m controller.recover)`. Recovery skips active jobs holding a filesystem lock, restores missing or outdated Redis snapshots, and enqueues unfinished stages. Stage tasks check the current job state, upload hashes and recorded artifact hashes. A validated NIfTI or glTF set can be reused on redelivery. The default broker visibility window is 24 hours; set `CAPP_VISIBILITY_SECONDS` above the longest expected stage when running larger acquisitions.

Optional settings are `CAPP_DATA` (absolute job root), `CAPP_PORT` (API port), and `CAPP_REDIS` (an existing Redis base URL without a DB suffix). When pointing to an existing Redis server, configure persistence there. The worker and API must share the job root and Redis configuration.

## Verification

The acceptance harness under `tests/` belongs to the full CWap development workspace and expects the model repositories and sample data to be present. It exercises error paths, calibration resume, job isolation, artifact validation, retries, stale-job recovery, and the EmbSAM-to-glTF handoff. The EmbSAM case uses a deterministic test mask. Add `--ctransformer` there to run the TIFF-only CTransformer and contact-export regression.
