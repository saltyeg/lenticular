from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .models import JobParams, JobResponse, StageRequest
from .pipeline import export_calibration_pdf, export_pdf, generate_views, interlace, reconstruct_scene, run_all
from .storage import create_job_from_upload, load_manifest, safe_asset_path, save_manifest
from .worker import QueuedTask, worker_queue


@asynccontextmanager
async def lifespan(_: FastAPI):
    worker_queue.start()
    yield
    worker_queue.stop()


app = FastAPI(title="Lenticular Print POC", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _parse_params(params_json: str | None) -> JobParams:
    if not params_json:
        return JobParams()
    return JobParams.model_validate_json(params_json)


def _run_or_enqueue(job_id: str, label: str, action, request: StageRequest | None = None) -> JobResponse:
    request = request or StageRequest()
    if request.sync:
        manifest = load_manifest(job_id)
        if request.params is not None:
            manifest.params = request.params
            save_manifest(manifest)
        manifest = action(manifest)
        return JobResponse.model_validate(manifest.model_dump())
    manifest = worker_queue.enqueue(QueuedTask(job_id=job_id, label=label, action=action, params=request.params))
    return JobResponse.model_validate(manifest.model_dump())


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/jobs", response_model=JobResponse)
async def create_job(file: UploadFile = File(...), params: str | None = Form(default=None)) -> JobResponse:
    manifest = await create_job_from_upload(file, _parse_params(params))
    return JobResponse.model_validate(manifest.model_dump())


@app.get("/api/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    return JobResponse.model_validate(load_manifest(job_id).model_dump())


@app.post("/api/jobs/{job_id}/reconstruct", response_model=JobResponse)
def api_reconstruct(job_id: str, request: StageRequest | None = None) -> JobResponse:
    return _run_or_enqueue(job_id, "reconstruct", reconstruct_scene, request)


@app.post("/api/jobs/{job_id}/run-depth", response_model=JobResponse)
def api_run_depth_compat(job_id: str, request: StageRequest | None = None) -> JobResponse:
    return _run_or_enqueue(job_id, "reconstruct", reconstruct_scene, request)


@app.post("/api/jobs/{job_id}/generate-views", response_model=JobResponse)
def api_generate_views(job_id: str, request: StageRequest | None = None) -> JobResponse:
    return _run_or_enqueue(job_id, "generate-views", generate_views, request)


@app.post("/api/jobs/{job_id}/interlace", response_model=JobResponse)
def api_interlace(job_id: str, request: StageRequest | None = None) -> JobResponse:
    return _run_or_enqueue(job_id, "interlace", interlace, request)


@app.post("/api/jobs/{job_id}/export", response_model=JobResponse)
def api_export(job_id: str, request: StageRequest | None = None) -> JobResponse:
    return _run_or_enqueue(job_id, "export", export_pdf, request)


@app.post("/api/jobs/{job_id}/export-calibration", response_model=JobResponse)
def api_export_calibration(job_id: str, request: StageRequest | None = None) -> JobResponse:
    return _run_or_enqueue(job_id, "export-calibration", export_calibration_pdf, request)


@app.post("/api/jobs/{job_id}/run-all", response_model=JobResponse)
def api_run_all(job_id: str, request: StageRequest | None = None) -> JobResponse:
    return _run_or_enqueue(job_id, "run-all", run_all, request)


@app.get("/api/jobs/{job_id}/assets/{asset_name:path}")
def get_asset(job_id: str, asset_name: str) -> FileResponse:
    path = safe_asset_path(job_id, asset_name)
    media_type = "application/pdf" if path.suffix.lower() == ".pdf" else None
    return FileResponse(path, media_type=media_type, filename=path.name)
