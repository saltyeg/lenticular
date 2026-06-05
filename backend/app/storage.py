from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps

from .config import DATA_DIR, DEFAULT_MAX_UPLOAD_MB
from .models import AssetLinks, JobManifest, JobParams, JobStatus, manifest_from_json, manifest_path, manifest_to_json
from .print_math import print_geometry


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def new_job_id() -> str:
    return f"job_{uuid.uuid4().hex[:16]}"


def job_dir(job_id: str) -> Path:
    safe_id = Path(job_id).name
    if safe_id != job_id:
        raise HTTPException(status_code=400, detail="Invalid job id")
    return DATA_DIR / job_id


def require_job_dir(job_id: str) -> Path:
    directory = job_dir(job_id)
    if not directory.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    return directory


def load_manifest(job_id: str) -> JobManifest:
    path = manifest_path(require_job_dir(job_id))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Job manifest not found")
    return manifest_from_json(path.read_text())


def save_manifest(manifest: JobManifest) -> JobManifest:
    directory = job_dir(manifest.id)
    directory.mkdir(parents=True, exist_ok=True)
    manifest.touch()
    manifest_path(directory).write_text(manifest_to_json(manifest))
    return manifest


def update_geometry(manifest: JobManifest) -> JobManifest:
    geometry = print_geometry(manifest.params.widthIn, manifest.params.heightIn, manifest.params.dpi, manifest.params.lpi)
    manifest.widthPx = geometry.width_px
    manifest.heightPx = geometry.height_px
    manifest.pitchPx = geometry.pitch_px
    return manifest


async def create_job_from_upload(upload: UploadFile, params: JobParams) -> JobManifest:
    ensure_data_dir()
    job_id = new_job_id()
    directory = job_dir(job_id)
    views_dir = directory / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

    contents = await upload.read()
    max_bytes = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Upload exceeds {DEFAULT_MAX_UPLOAD_MB} MB")

    original_path = directory / "source_original"
    original_path.write_bytes(contents)

    manifest = JobManifest(id=job_id, params=params)
    update_geometry(manifest)

    try:
        with Image.open(original_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            fitted = ImageOps.fit(
                image,
                (manifest.widthPx or 1, manifest.heightPx or 1),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
            source_path = directory / "source.png"
            fitted.save(source_path, dpi=(params.dpi, params.dpi))
    except Exception as exc:  # pragma: no cover - exercised by FastAPI error handling
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    manifest.status = JobStatus.UPLOADED
    manifest.assets = AssetLinks(source=f"/api/jobs/{job_id}/assets/source.png")
    save_manifest(manifest)
    return manifest


def safe_asset_path(job_id: str, asset_name: str) -> Path:
    directory = require_job_dir(job_id).resolve()
    candidate = (directory / asset_name).resolve()
    if directory not in candidate.parents and candidate != directory:
        raise HTTPException(status_code=400, detail="Invalid asset path")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return candidate


def clear_views(directory: Path) -> None:
    views_dir = directory / "views"
    views_dir.mkdir(exist_ok=True)
    for path in views_dir.glob("view_*.png"):
        path.unlink()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2))
