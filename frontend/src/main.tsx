import React from "react";
import { createRoot } from "react-dom/client";
import { Download, FileImage, Gauge, Layers3, Play, RefreshCw, Upload } from "lucide-react";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

type LensOrientation = "vertical" | "horizontal";
type ColorMode = "color" | "grayscale";
type LayoutMode = "one_up" | "two_up";
type ViewOrder = "normal" | "reversed";
type ViewBackend = "3d_photo_inpainting" | "layered_inpaint";

type JobParams = {
  widthIn: number;
  heightIn: number;
  dpi: number;
  lpi: number;
  views: number;
  lensOrientation: LensOrientation;
  colorMode: ColorMode;
  layout: LayoutMode;
  viewBackend: ViewBackend;
  parallaxPct: number;
  secondParallaxPct: number;
  convergence: number;
  maxParallaxPx: number;
  phaseOffsetPx: number;
  viewOrder: ViewOrder;
  invertGeometry: boolean;
  inpaintHiddenRegions: boolean;
};

type Job = {
  id: string;
  status: string;
  activeStage: string;
  activeStep: string | null;
  params: JobParams;
  assets: {
    source?: string | null;
    geometry?: string | null;
    cleanPlate?: string | null;
    scene?: string | null;
    interlaced?: string | null;
    printPdf?: string | null;
    calibrationPdf?: string | null;
    views: string[];
  };
  reconstructionBackend?: string | null;
  reconstructionMessage?: string | null;
  progressLabel?: string | null;
  progressDetail?: string | null;
  progress?: number | null;
  telemetry: Array<{
    at: string;
    label: string;
    detail?: string | null;
    progress?: number | null;
  }>;
  widthPx?: number | null;
  heightPx?: number | null;
  pitchPx?: number | null;
  error?: string | null;
};

const defaultParams: JobParams = {
  widthIn: 6,
  heightIn: 4,
  dpi: 600,
  lpi: 50,
  views: 12,
  lensOrientation: "vertical",
  colorMode: "color",
  layout: "one_up",
  viewBackend: "3d_photo_inpainting",
  parallaxPct: 0.0025,
  secondParallaxPct: 0.0025,
  convergence: 0.5,
  maxParallaxPx: 0,
  phaseOffsetPx: 0,
  viewOrder: "normal",
  invertGeometry: false,
  inpaintHiddenRegions: false,
};

function assetUrl(path?: string | null): string | undefined {
  if (!path) return undefined;
  return `${API_BASE}${path}`;
}

function recommendedViews(dpi: number, lpi: number): number {
  return Math.max(2, Math.round(dpi / Math.max(lpi, 1)));
}

function App() {
  const [file, setFile] = React.useState<File | null>(null);
  const [params, setParams] = React.useState<JobParams>(defaultParams);
  const [job, setJob] = React.useState<Job | null>(null);
  const [busy, setBusy] = React.useState(false);
  const [selectedView, setSelectedView] = React.useState(0);
  const [message, setMessage] = React.useState<string | null>(null);

  React.useEffect(() => {
    if (!job || job.activeStage === "idle") return;
    const timer = window.setInterval(async () => {
      const next = await fetchJob(job.id);
      setJob(next);
      if (next.activeStage === "idle") {
        window.clearInterval(timer);
        setBusy(false);
      }
    }, 1400);
    return () => window.clearInterval(timer);
  }, [job?.id, job?.activeStage]);

  async function fetchJob(id: string): Promise<Job> {
    const response = await fetch(`${API_BASE}/api/jobs/${id}`);
    if (!response.ok) throw new Error(await response.text());
    return response.json();
  }

  async function createAndRun() {
    if (!file) {
      setMessage("Choose an image first.");
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("params", JSON.stringify(params));
      const createResponse = await fetch(`${API_BASE}/api/jobs`, { method: "POST", body: form });
      if (!createResponse.ok) throw new Error(await createResponse.text());
      const created: Job = await createResponse.json();
      setJob(created);
      const runResponse = await fetch(`${API_BASE}/api/jobs/${created.id}/run-all`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ params, sync: false }),
      });
      if (!runResponse.ok) throw new Error(await runResponse.text());
      setJob(await runResponse.json());
    } catch (error) {
      setBusy(false);
      setMessage(error instanceof Error ? error.message : "Job failed.");
    }
  }

  async function rerunAll() {
    if (!job) return;
    setBusy(true);
    setMessage(null);
    const response = await fetch(`${API_BASE}/api/jobs/${job.id}/run-all`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ params, sync: false }),
    });
    if (!response.ok) {
      setBusy(false);
      setMessage(await response.text());
      return;
    }
    setJob(await response.json());
  }

  const pixelSummary = job?.widthPx && job.heightPx && job.pitchPx
    ? `${job.widthPx} x ${job.heightPx}px, ${job.pitchPx.toFixed(4)} px pitch`
    : `${Math.round(params.widthIn * params.dpi)} x ${Math.round(params.heightIn * params.dpi)}px`;
  const printWidthPx = Math.max(1, Math.round(params.widthIn * params.dpi));
  const parallaxPx = params.parallaxPct * printWidthPx;
  const secondParallaxPx = params.secondParallaxPct * printWidthPx;
  const progressValue = typeof job?.progress === "number" ? Math.max(0, Math.min(100, job.progress)) : null;
  const recentTelemetry = (job?.telemetry ?? []).slice(-6).reverse();

  return (
    <main className="appShell">
      <section className="toolbar">
        <div>
          <h1>Lenticular Print POC</h1>
          <p>Single image to reconstructed views and print-ready interlaced output.</p>
        </div>
        <div className="toolbarActions">
          <button className="secondaryButton" type="button" onClick={rerunAll} disabled={!job || busy} title="Regenerate current job">
            <RefreshCw size={18} />
            Regenerate
          </button>
          <button className="primaryButton" type="button" onClick={createAndRun} disabled={busy} title="Upload and run full pipeline">
            {busy ? <Gauge size={18} /> : <Play size={18} />}
            {busy ? "Running" : "Run"}
          </button>
        </div>
      </section>

      <section className="workbench">
        <aside className="controlPanel">
          <label className="fileDrop">
            <Upload size={22} />
            <span>{file ? file.name : "Upload image"}</span>
            <input type="file" accept="image/*" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
          </label>

          <div className="controlGrid">
            <NumberField label="Width in" value={params.widthIn} step={0.1} onChange={(widthIn) => setParams({ ...params, widthIn })} />
            <NumberField label="Height in" value={params.heightIn} step={0.1} onChange={(heightIn) => setParams({ ...params, heightIn })} />
            <NumberField
              label="DPI"
              value={params.dpi}
              step={100}
              onChange={(dpi) => {
                const nextDpi = Math.round(dpi);
                setParams({ ...params, dpi: nextDpi, views: recommendedViews(nextDpi, params.lpi) });
              }}
            />
            <NumberField
              label="LPI"
              value={params.lpi}
              step={0.01}
              onChange={(lpi) => setParams({ ...params, lpi, views: recommendedViews(params.dpi, lpi) })}
            />
            <NumberField label="Views" value={params.views} step={1} onChange={(views) => setParams({ ...params, views: Math.round(views) })} />
            <NumberField label="Max px cap" value={params.maxParallaxPx} step={1} onChange={(maxParallaxPx) => setParams({ ...params, maxParallaxPx })} />
          </div>

          <Segmented label="Renderer" value={params.viewBackend} options={["3d_photo_inpainting", "layered_inpaint"]} onChange={(viewBackend) => setParams({ ...params, viewBackend })} />

          <SliderField label={params.layout === "two_up" ? "Parallax 1 px" : "Parallax px"} min={0} max={36} step={1} value={parallaxPx} onChange={(nextParallaxPx) => setParams({ ...params, parallaxPct: nextParallaxPx / printWidthPx })} />
          {params.layout === "two_up" ? (
            <SliderField label="Parallax 2 px" min={0} max={36} step={1} value={secondParallaxPx} onChange={(nextSecondParallaxPx) => setParams({ ...params, secondParallaxPct: nextSecondParallaxPx / printWidthPx })} />
          ) : null}
          <SliderField label="Converge" min={0} max={1} step={0.01} value={params.convergence} onChange={(convergence) => setParams({ ...params, convergence })} />
          <SliderField label="Phase px" min={-24} max={24} step={0.1} value={params.phaseOffsetPx} onChange={(phaseOffsetPx) => setParams({ ...params, phaseOffsetPx })} />

          <Segmented label="Lenses" value={params.lensOrientation} options={["vertical", "horizontal"]} onChange={(lensOrientation) => setParams({ ...params, lensOrientation })} />
          <Segmented label="Color" value={params.colorMode} options={["color", "grayscale"]} onChange={(colorMode) => setParams({ ...params, colorMode })} />
          <Segmented label="Layout" value={params.layout} options={["one_up", "two_up"]} onChange={(layout) => setParams({ ...params, layout })} />
          <Segmented label="Order" value={params.viewOrder} options={["normal", "reversed"]} onChange={(viewOrder) => setParams({ ...params, viewOrder })} />

          <label className="checkRow">
            <input type="checkbox" checked={params.inpaintHiddenRegions} onChange={(event) => setParams({ ...params, inpaintHiddenRegions: event.target.checked })} />
            Inpaint hidden regions
          </label>

          <label className="checkRow">
            <input type="checkbox" checked={params.invertGeometry} onChange={(event) => setParams({ ...params, invertGeometry: event.target.checked })} />
            Invert geometry
          </label>

          <div className="metrics">
            <span>{pixelSummary}</span>
            <span>{job?.status ?? "ready"}</span>
            <span>{job?.activeStep ?? "idle"}</span>
            <span>{job?.reconstructionBackend ?? "reconstruction pending"}</span>
          </div>
          {job ? (
            <section className="telemetryPanel">
              <div className="telemetryHeader">
                <span>{job.progressLabel ?? "Waiting"}</span>
                <span>{progressValue === null ? "" : `${Math.round(progressValue)}%`}</span>
              </div>
              <div className="progressTrack">
                <div className="progressFill" style={{ width: `${progressValue ?? 0}%` }} />
              </div>
              {job.progressDetail ? <p>{job.progressDetail}</p> : null}
              {recentTelemetry.length ? (
                <ol>
                  {recentTelemetry.map((event, index) => (
                    <li key={`${event.at}-${index}`}>
                      <span>{event.label}</span>
                      {event.detail ? <small>{event.detail}</small> : null}
                    </li>
                  ))}
                </ol>
              ) : null}
            </section>
          ) : null}
          {job?.reconstructionMessage && <p className="noteText">{job.reconstructionMessage}</p>}
          {message && <p className="errorText">{message}</p>}
          {job?.error && <p className="errorText">{job.error}</p>}
        </aside>

        <section className="previewArea">
          <div className="previewGrid">
            <Preview title="Source" icon={<FileImage size={18} />} src={assetUrl(job?.assets.source)} />
            <Preview title="Geometry" icon={<Gauge size={18} />} src={assetUrl(job?.assets.geometry)} />
            <Preview title="Clean Plate" icon={<FileImage size={18} />} src={assetUrl(job?.assets.cleanPlate)} />
            <Preview title={`View ${selectedView + 1}`} icon={<Layers3 size={18} />} src={assetUrl(job?.assets.views[selectedView])} />
            <Preview title="Interlaced" icon={<FileImage size={18} />} src={assetUrl(job?.assets.interlaced)} />
          </div>

          {job?.assets.views.length ? (
            <div className="viewScrubber">
              <input
                type="range"
                min={0}
                max={job.assets.views.length - 1}
                value={selectedView}
                onChange={(event) => setSelectedView(Number(event.target.value))}
              />
            </div>
          ) : null}

          <div className="downloadBar">
            <a className={!job?.assets.interlaced ? "downloadLink disabled" : "downloadLink"} href={assetUrl(job?.assets.interlaced)} download>
              <Download size={18} />
              PNG
            </a>
            <a className={!job?.assets.printPdf ? "downloadLink disabled" : "downloadLink"} href={assetUrl(job?.assets.printPdf)} download>
              <Download size={18} />
              Print PDF
            </a>
            <a className={!job?.assets.calibrationPdf ? "downloadLink disabled" : "downloadLink"} href={assetUrl(job?.assets.calibrationPdf)} download>
              <Download size={18} />
              Calibration
            </a>
            <a className={!job?.assets.scene ? "downloadLink disabled" : "downloadLink"} href={assetUrl(job?.assets.scene)} download>
              <Download size={18} />
              SHARP PLY
            </a>
          </div>
          <p className="printNotice">Previews are approximate. Print PDFs at 100% scale with fit-to-page disabled.</p>
        </section>
      </section>
    </main>
  );
}

function NumberField({ label, value, step, onChange }: { label: string; value: number; step: number; onChange: (value: number) => void }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input type="number" value={value} step={step} onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}

function SliderField({ label, min, max, step, value, onChange }: { label: string; min: number; max: number; step: number; value: number; onChange: (value: number) => void }) {
  return (
    <label className="field sliderField">
      <span>{label}: {value.toFixed(step < 0.1 ? 2 : 1)}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}

function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: T[]; onChange: (value: T) => void }) {
  return (
    <div className="segmented">
      <span>{label}</span>
      <div>
        {options.map((option) => (
          <button key={option} type="button" className={option === value ? "active" : ""} onClick={() => onChange(option)}>
            {option.replace(/_/g, " ")}
          </button>
        ))}
      </div>
    </div>
  );
}

function Preview({ title, icon, src }: { title: string; icon: React.ReactNode; src?: string }) {
  return (
    <figure className="previewPane">
      <figcaption>{icon}<span>{title}</span></figcaption>
      {src ? <img src={src} alt={title} /> : <div className="emptyPreview" />}
    </figure>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
