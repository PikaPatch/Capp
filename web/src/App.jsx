import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE = (import.meta.env.VITE_CAPP_API || "/api").replace(/\/$/, "");

function apiUrl(path) {
  return `${API_BASE}${path}`;
}

async function readError(response) {
  let detail = `Request failed (${response.status})`;
  try {
    const payload = await response.json();
    detail = payload.detail || detail;
  } catch {
    // Keep the HTTP status when the server did not return JSON.
  }
  return detail;
}

function formatBytes(bytes) {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function displayStage(status) {
  const names = {
    metadata: "Inspecting TIFF metadata",
    cmap: "Running CMap",
    ctransformer: "Running CTransformer",
    cshaper: "Running CShaper",
    gltf: "Building cell glTF",
    contacts: "Exporting contacts",
  };
  return names[status?.stage] || status?.stage || "Preparing job";
}

const sessionKey = "capp.currentJob";
const DEFAULT_Z_SPACING = "0.42";

function savedJob() {
  try {
    const value = JSON.parse(sessionStorage.getItem(sessionKey));
    return value?.job_id && value.job_token && value.status_url === `/jobs/${value.job_id}` ? value : null;
  } catch {
    return null;
  }
}

function ProgressDetails({ status }) {
  const detail = status?.stage_progress || {};
  const entries = Object.entries(detail).filter(
    ([key, value]) => key !== "stage" && key !== "percent" && value !== null && value !== undefined,
  );
  if (!entries.length) return null;
  return (
    <div className="progress-details">
      {entries.map(([key, value]) => (
        <span key={key}>
          {key.replaceAll("_", " ")} <strong>{String(value)}</strong>
        </span>
      ))}
    </div>
  );
}

function SecureArtifactDownload({ job, artifact, label, filename }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function download() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(apiUrl(`${job.status_url}/files/${artifact}`), {
        headers: { Authorization: `Bearer ${job.job_token}` },
      });
      if (!response.ok) throw new Error(await readError(response));
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <button className="secondary-button" type="button" disabled={busy} onClick={download}>
        {busy ? "Preparing download…" : label}
      </button>
      {error && <div className="error-box">{error}</div>}
    </>
  );
}

function OnDemandOperation({ job, initial, operation, title, artifacts = [], onViewModel }) {
  const [state, setState] = useState(initial || { status: "not_requested" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const endpoint = `${job.status_url}/${operation}`;
  const active = ["queued", "running"].includes(state.status);

  useEffect(() => {
    if (busy || state.status === "completed") return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const response = await fetch(apiUrl(endpoint), {
          headers: { Authorization: `Bearer ${job.job_token}` }, cache: "no-store", signal: controller.signal,
        });
        if (!response.ok) throw new Error(await readError(response));
        const next = await response.json();
        if (!controller.signal.aborted) {
          setState(next);
          setError("");
        }
      } catch (err) {
        if (!controller.signal.aborted) setError(err.message);
      }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, active ? 1000 : 5000);
    }
    timer = window.setTimeout(poll, active ? 500 : 5000);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [endpoint, job.job_token, active, busy, state.status]);

  async function handleClick() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(apiUrl(endpoint), {
        method: "POST",
        headers: { Authorization: `Bearer ${job.job_token}` }, cache: "no-store",
      });
      if (!response.ok) {
        throw new Error(await readError(response));
      }
      setState(await response.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const labels = {
    not_requested: title,
    queued: `${title} queued…`,
    running: `${title} running…`,
    failed: `Retry ${title.toLowerCase()}`,
    completed: operation === "nuclei" && !state.artifacts?.nuclei_gltf
      ? "Generate nuclei glTF" : `${title} complete`,
  };
  const availableArtifacts = artifacts.filter(({ key }) => (
    state.artifacts?.[key] || (key === "shape_descriptors" && state.path)
  ));
  return (
    <div className="analysis-action" aria-live="polite">
      <button className="secondary-button" type="button" disabled={busy || active} onClick={handleClick}>
        {labels[state.status]}
      </button>
      {state.status === "completed" && operation === "contacts" && (
        <p className="operation-summary">
          {state.contact_pair_count} contact pairs · {state.contact_voxel_count} contact voxels
        </p>
      )}
      {state.status === "completed" && operation === "nuclei" && (
        <p className="operation-summary">{state.nucleus_count} nuclei detected</p>
      )}
      <ProgressDetails status={{ stage_progress: state.stage_progress }} />
      {availableArtifacts.length > 0 && (
        <div className="analysis-downloads">
          {state.status === "completed" && state.artifacts?.nuclei_gltf && onViewModel && (
            <button className="secondary-button" type="button" onClick={onViewModel}>View nuclei in 3D</button>
          )}
          {availableArtifacts.map(({ key, label, filename }) => (
            <SecureArtifactDownload key={key} job={job} artifact={key} label={label} filename={filename} />
          ))}
        </div>
      )}
      {(error || state.error) && <div className="error-box">{error || state.error}</div>}
    </div>
  );
}

function App() {
  const [job, setJob] = useState(savedJob);
  const [model, setModel] = useState(job?.method || "CTransformer");
  const [zipFile, setZipFile] = useState(null);
  const [csvFile, setCsvFile] = useState(null);
  const [sample, setSample] = useState("");
  const [timepoint, setTimepoint] = useState("");
  const [xySpacing, setXySpacing] = useState("");
  const [zSpacing, setZSpacing] = useState(DEFAULT_Z_SPACING);
  const [xyFromMetadata, setXyFromMetadata] = useState(false);
  const [zFromMetadata, setZFromMetadata] = useState(false);
  const [embsamDataShape, setEmbsamDataShape] = useState("");
  const [embsamDevice, setEmbsamDevice] = useState("auto");
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(Boolean(job));
  const [modelUrl, setModelUrl] = useState("");
  const [viewingNuclei, setViewingNuclei] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [calibration, setCalibration] = useState({ xy: "", z: "" });
  const modelRequest = useRef(null);

  const validSpacing = (fromMetadata, value) => (
    fromMetadata || (value !== "" && Number.isFinite(Number(value)) && Number(value) > 0)
  );
  const canSubmit = Boolean(zipFile)
    && (!['CMap', 'EmbSAM'].includes(model) || Boolean(csvFile))
    && validSpacing(xyFromMetadata, xySpacing)
    && validSpacing(zFromMetadata, zSpacing);
  const completed = status?.status === "completed";
  const progress = Math.max(0, Math.min(100, Number(status?.percent || 0)));
  const resultSummary = useMemo(() => {
    if (!completed) return [];
    return [["Cells", status.cell_count], ["Cell meshes", status.mesh_count]]
      .filter(([, value]) => value !== undefined && value !== null);
  }, [completed, status]);

  useEffect(() => {
    return () => {
      if (modelUrl) URL.revokeObjectURL(modelUrl);
    };
  }, [modelUrl]);

  async function fetchStatus(jobInfo) {
    const response = await fetch(apiUrl(jobInfo.status_url), {
      headers: { Authorization: `Bearer ${jobInfo.job_token}` },
      cache: "no-store",
    });
    if (!response.ok) throw Object.assign(new Error(await readError(response)), { status: response.status });
    return response.json();
  }

  async function loadModel(jobInfo, artifact = "gltf") {
    modelRequest.current?.abort();
    const controller = new AbortController();
    modelRequest.current = controller;
    setLoadingModel(true);
    try {
      await import("@google/model-viewer");
      const response = await fetch(apiUrl(`${jobInfo.status_url}/files/${artifact}`), {
        headers: { Authorization: `Bearer ${jobInfo.job_token}` },
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(await readError(response));
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      const blobUrl = URL.createObjectURL(blob);
      setViewingNuclei(artifact === "nuclei_gltf");
      setModelUrl((previous) => {
        if (previous) URL.revokeObjectURL(previous);
        return blobUrl;
      });
    } catch (requestError) {
      if (!controller.signal.aborted) setError(requestError.message);
    } finally {
      if (!controller.signal.aborted) setLoadingModel(false);
    }
  }

  useEffect(() => {
    if (!job) return;
    let stopped = false;
    let timer;
    const poll = async () => {
      try {
        const nextStatus = await fetchStatus(job);
        if (stopped) return;
        setStatus(nextStatus);
        if (nextStatus.status === "completed") {
          setBusy(false);
          await loadModel(job);
          return;
        } else if (["failed", "cancelled"].includes(nextStatus.status)) {
          setBusy(false);
          return;
        }
      } catch (requestError) {
        if (!stopped) setError(requestError.message);
        if (!stopped && [401, 404].includes(requestError.status)) {
          setBusy(false);
          return;
        }
      }
      if (!stopped) timer = window.setTimeout(poll, 1000);
    };
    poll();
    return () => { stopped = true; window.clearTimeout(timer); modelRequest.current?.abort(); };
  }, [job]);

  async function submit(event) {
    event.preventDefault();
    if (!canSubmit || busy) return;
    setError("");
    setJob(null);
    setLoadingModel(false);
    setStatus(null);
    setModelUrl((previous) => {
      if (previous) URL.revokeObjectURL(previous);
      return "";
    });
    setBusy(true);
    const form = new FormData();
    form.append("membrane", zipFile);
    form.append("method", model);
    if (csvFile) form.append("tracing", csvFile);
    if (sample.trim()) form.append("sample", sample.trim());
    if (timepoint !== "") form.append("timepoint", timepoint);
    form.append("xy_from_metadata", String(xyFromMetadata));
    form.append("z_from_metadata", String(zFromMetadata));
    if (model === "EmbSAM") {
      if (embsamDataShape.trim()) form.append("embsam_data_shape", embsamDataShape.trim());
      form.append("embsam_device", embsamDevice);
    }
    if (!xyFromMetadata) form.append("xy_spacing_um", xySpacing);
    if (!zFromMetadata) form.append("z_spacing_um", zSpacing);
    try {
      const response = await fetch(apiUrl("/jobs"), { method: "POST", body: form });
      if (!response.ok) throw new Error(await readError(response));
      const jobInfo = { ...await response.json(), method: model };
      setJob(jobInfo);
      try { sessionStorage.setItem(sessionKey, JSON.stringify(jobInfo)); } catch { /* Storage is optional. */ }
    } catch (requestError) {
      setBusy(false);
      setError(requestError.message);
    }
  }

  async function submitCalibration(event) {
    event.preventDefault();
    if (!job) return;
    const required = Object.keys(status?.required_input || {});
    const values = {};
    for (const field of required) {
      const key = field === "xy_spacing_um" ? "xy" : "z";
      if (!calibration[key]) return;
      values[field] = Number(calibration[key]);
    }
    setError("");
    try {
      const response = await fetch(apiUrl(`${job.status_url}/calibration`), {
        method: "POST",
        headers: {
          Authorization: `Bearer ${job.job_token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(values),
      });
      if (!response.ok) throw new Error(await readError(response));
      setStatus(await response.json());
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand-mark">C</div>
        <div>
          <p className="eyebrow">CWap segmentation</p>
          <h1>Run a model on your embryo stack</h1>
        </div>
        <div className="api-status"><span /> Capp API</div>
      </header>

      <div className="layout">
        <section className="panel setup-panel">
          <div className="section-heading">
            <div>
              <p className="eyebrow">New job</p>
              <h2>Upload and run</h2>
            </div>
            <span className="step">01</span>
          </div>

          <form onSubmit={submit}>
            <fieldset disabled={busy}>
              <label className="field-label">Model</label>
              <div className="model-choice">
                <button type="button" className={model === "CTransformer" ? "choice active" : "choice"} onClick={() => setModel("CTransformer")}>
                  <span className="choice-icon">CT</span>
                  <span><strong>CTransformer</strong><small>TIFF ZIP only</small></span>
                  <i>{model === "CTransformer" ? "✓" : ""}</i>
                </button>
                <button type="button" className={model === "CShaper" ? "choice active" : "choice"} onClick={() => setModel("CShaper")}>
                  <span className="choice-icon cmap">CS</span>
                  <span><strong>CShaper</strong><small>TIFF ZIP only</small></span>
                  <i>{model === "CShaper" ? "✓" : ""}</i>
                </button>
                <button type="button" className={model === "CMap" ? "choice active" : "choice"} onClick={() => setModel("CMap")}>
                  <span className="choice-icon cmap">CM</span>
                  <span><strong>CMap</strong><small>TIFF ZIP + tracing CSV</small></span>
                  <i>{model === "CMap" ? "✓" : ""}</i>
                </button>
                <button type="button" className={model === "EmbSAM" ? "choice active" : "choice"} onClick={() => setModel("EmbSAM")}>
                  <span className="choice-icon">ES</span>
                  <span><strong>EmbSAM</strong><small>TIFF ZIP + tracing CSV</small></span>
                  <i>{model === "EmbSAM" ? "✓" : ""}</i>
                </button>
              </div>

              <label className="field-label" htmlFor="tiff-upload">Membrane TIFF ZIP <em>required</em></label>
              <label className={zipFile ? "file-drop selected" : "file-drop"} htmlFor="tiff-upload">
                <input id="tiff-upload" type="file" accept=".zip,application/zip" onChange={(event) => setZipFile(event.target.files?.[0] || null)} />
                <span className="upload-icon">↑</span>
                <span><strong>{zipFile ? zipFile.name : "Choose a zipped TIFF stack"}</strong><small>{zipFile ? formatBytes(zipFile.size) : "ZIP files are inspected before the run"}</small></span>
              </label>

              {(model === "CMap" || model === "EmbSAM") && (
                <>
                  <label className="field-label" htmlFor="csv-upload">Tracing CSV <em>required for {model}</em></label>
                  <label className={csvFile ? "file-drop selected compact" : "file-drop compact"} htmlFor="csv-upload">
                    <input id="csv-upload" type="file" accept=".csv,text/csv" onChange={(event) => setCsvFile(event.target.files?.[0] || null)} />
                    <span className="upload-icon">↑</span>
                    <span><strong>{csvFile ? csvFile.name : "Choose cell,time,x,y,z CSV"}</strong><small>{csvFile ? formatBytes(csvFile.size) : model === "EmbSAM" ? "Tracing coordinates define cell prompts" : "Coordinates are checked against the TIFF planes"}</small></span>
                  </label>
                </>
              )}

              {model === "EmbSAM" && (
                <div className="two-columns spacing-fields">
                  <div>
                    <label className="field-label" htmlFor="embsam-shape">EmbSAM output grid <small>optional I,J,K</small></label>
                    <input id="embsam-shape" value={embsamDataShape} onChange={(event) => setEmbsamDataShape(event.target.value)} placeholder="Automatic from image size and spacing" />
                  </div>
                  <div>
                    <label className="field-label" htmlFor="embsam-device">Inference device</label>
                    <select id="embsam-device" value={embsamDevice} onChange={(event) => setEmbsamDevice(event.target.value)}>
                      <option value="auto">Automatic</option><option value="mps">Apple MPS</option><option value="cuda">CUDA</option><option value="cpu">CPU</option>
                    </select>
                  </div>
                </div>
              )}

              <div className="two-columns">
                <div><label className="field-label" htmlFor="sample">Sample <small>optional</small></label><input id="sample" value={sample} onChange={(event) => setSample(event.target.value)} placeholder="Detected from filename" /></div>
                <div><label className="field-label" htmlFor="timepoint">Timepoint <small>optional</small></label><input id="timepoint" type="number" min="0" value={timepoint} onChange={(event) => setTimepoint(event.target.value)} placeholder="Detected from filename" /></div>
              </div>
              <div className="spacing-section">
                <label className="field-label">Acquisition spacing <em>required</em></label>
                <p className="spacing-note">Values are in micrometers. Choose TIFF metadata separately for each axis.</p>
                <div className="two-columns spacing-fields">
                  <div>
                    <label className="field-label" htmlFor="xy">XY µm / pixel</label>
                    <input id="xy" type="number" min="0" step="any" required={!xyFromMetadata}
                      disabled={xyFromMetadata} value={xySpacing}
                      onChange={(event) => setXySpacing(event.target.value)} placeholder="Enter XY spacing" />
                    <label className="spacing-choice"><input type="checkbox" checked={xyFromMetadata}
                      onChange={(event) => setXyFromMetadata(event.target.checked)} />Use TIFF metadata</label>
                  </div>
                  <div>
                    <label className="field-label" htmlFor="z">Z µm / plane</label>
                    <input id="z" type="number" min="0" step="any" required={!zFromMetadata}
                      disabled={zFromMetadata} value={zSpacing}
                      onChange={(event) => setZSpacing(event.target.value)} />
                    <label className="spacing-choice"><input type="checkbox" checked={zFromMetadata}
                      onChange={(event) => setZFromMetadata(event.target.checked)} />Use TIFF metadata</label>
                  </div>
                </div>
              </div>
            </fieldset>
            <button className="run-button" type="submit" disabled={!canSubmit || busy}>{busy ? "Job running…" : `Run ${model}`}</button>
          </form>
          {error && <div className="error-box">{error}</div>}
        </section>

        <section className="panel monitor-panel">
          <div className="section-heading">
            <div><p className="eyebrow">Live job</p><h2>{status ? displayStage(status) : "Waiting for a run"}</h2></div>
            <span className={`status-pill ${status?.status || "idle"}`}>{status?.status || "idle"}</span>
          </div>
          {status ? (
            <>
              <div className="progress-track"><span style={{ width: `${progress}%` }} /></div>
              <div className="progress-line"><strong>{Math.round(progress)}%</strong><span>{status.stage_progress?.stage || "queued"}</span></div>
              <ProgressDetails status={status} />
              <div className="job-meta"><span>Job</span><code>{job.job_id}</code></div>
              <SecureArtifactDownload job={job} artifact="pipeline_summary" label="Pipeline run summary (JSON)" filename="pipeline_summary.json" />
              {status.status === "waiting_for_input" && (
                <form className="calibration-box" onSubmit={submitCalibration}>
                  <strong>Calibration confirmation needed</strong>
                  <p>{Object.entries(status.required_input || {}).map(([key, value]) => `${key.replaceAll("_", " ")}: ${value}`).join(" · ")}</p>
                  {status.calibration_blocked ? <p>Resample the TIFFs to square XY pixels, then submit a new job.</p> : (
                    <>
                      <div className="two-columns">
                        {Object.keys(status.required_input || {}).includes("xy_spacing_um") && (
                          <input aria-label="Override XY spacing in micrometers" type="number" min="0" step="any" placeholder="XY µm / pixel" value={calibration.xy} onChange={(event) => setCalibration({ ...calibration, xy: event.target.value })} />
                        )}
                        {Object.keys(status.required_input || {}).includes("z_spacing_um") && (
                          <input aria-label="Override Z spacing in micrometers" type="number" min="0" step="any" placeholder="Z µm / plane" value={calibration.z} onChange={(event) => setCalibration({ ...calibration, z: event.target.value })} />
                        )}
                      </div>
                      <button className="secondary-button" type="submit">Use entered spacing</button>
                    </>
                  )}
                </form>
              )}
              {status.status === "failed" && <div className="error-box">{status.error || "The job failed. Check the Capp logs for details."}</div>}
              {completed && (
                <div className="result-block">
                  <div className="result-summary">{resultSummary.map(([label, value]) => <div key={label}><strong>{value}</strong><span>{label}</span></div>)}</div>
                  <div className="result-actions"><button className="secondary-button" type="button" onClick={() => loadModel(job)} disabled={loadingModel}>{loadingModel ? "Loading viewer…" : "View cells in 3D"}</button><a className="text-link" href={apiUrl(`${job.status_url}/files/tiff_report`)} target="_blank" rel="noreferrer">TIFF report</a></div>
                  <OnDemandOperation key={job.job_id + "-shapes"} job={job}
                    initial={status.shape_descriptors} operation="shape-descriptors"
                    title="Calculate shape descriptors"
                    artifacts={[{ key: "shape_descriptors", label: "Download shape descriptors (CSV)", filename: "shape_descriptors.csv" }]} />
                  {["CTransformer", "CShaper"].includes(status.method) && (
                    <>
                      <OnDemandOperation key={job.job_id + "-contacts"} job={job}
                        initial={status.contacts} operation="contacts" title="Export cell contacts"
                        artifacts={[
                          { key: "contact_pairs", label: "Contact pairs (CSV)", filename: "contact_pairs.csv" },
                          { key: "contacts_gltf", label: "Contact surfaces (glTF)", filename: "contacts.gltf" },
                          { key: "contact_masks", label: "Contact masks (ZIP)", filename: "pair_masks.zip" },
                        ]} />
                      <OnDemandOperation key={job.job_id + "-nuclei"} job={job}
                        initial={status.nuclei} operation="nuclei" title="Generate pseudo-nuclei"
                        onViewModel={() => loadModel(job, "nuclei_gltf")}
                        artifacts={[
                          { key: "nuclei_gltf", label: "Download nuclei model (glTF)", filename: "nuclei.gltf" },
                          { key: "pseudo_nuclei", label: "Pseudo-nuclei (NIfTI)", filename: "pseudoRawNuc.nii.gz" },
                          { key: "nuclei_locations", label: "Nuclei locations (CSV)", filename: "nuclei_locations.csv" },
                        ]} />
                    </>
                  )}
                  {status.method === "CMap" && (
                    <OnDemandOperation key={job.job_id + "-cmap-contacts"} job={job}
                      initial={status.cmap_contacts} operation="cmap-contacts" title="Calculate cell contacts"
                      artifacts={[
                        { key: "cmap_contact_areas", label: "Contact areas (CSV)", filename: "contact_areas.csv" },
                        { key: "cmap_contact_summary", label: "Contact summary (JSON)", filename: "summary.json" },
                      ]} />
                  )}
                </div>
              )}
            </>
          ) : <div className="empty-state"><div className="empty-orbit" /><p>Upload a stack to see inspection, segmentation, mesh export, and contact progress here.</p></div>}
        </section>
      </div>

      {modelUrl && completed && <section className="viewer-panel"><div className="viewer-heading"><div><p className="eyebrow">{viewingNuclei ? "Output / nuclei / nuclei.gltf" : "Output / glTF / aligned.gltf"}</p><h2>{viewingNuclei ? "Detected nuclei" : "Cell structure"}</h2></div><span>Interactive 3D</span></div><model-viewer src={modelUrl} camera-controls auto-rotate shadow-intensity="0.55" exposure="0.95" interaction-prompt="none" alt={viewingNuclei ? "Detected embryo nuclei" : "Segmented embryo cell model"} /></section>}
    </main>
  );
}

export default App;
