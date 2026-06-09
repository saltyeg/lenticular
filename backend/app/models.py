from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from .print_math import recommended_view_count


class JobStatus(str, Enum):
    CREATED = "created"
    UPLOADED = "uploaded"
    RECONSTRUCTED = "reconstructed"
    VIEWS_READY = "views_ready"
    INTERLACED_READY = "interlaced_ready"
    EXPORTED = "exported"
    FAILED = "failed"


class ActiveStage(str, Enum):
    IDLE = "idle"
    QUEUED = "queued"
    RUNNING = "running"


class LensOrientation(str, Enum):
    VERTICAL = "vertical"
    HORIZONTAL = "horizontal"


class ColorMode(str, Enum):
    COLOR = "color"
    GRAYSCALE = "grayscale"


class LayoutMode(str, Enum):
    ONE_UP = "one_up"
    TWO_UP = "two_up"


class ViewOrder(str, Enum):
    NORMAL = "normal"
    REVERSED = "reversed"


class ViewBackend(str, Enum):
    THREE_D_PHOTO_INPAINTING = "3d_photo_inpainting"
    SHARP_AUTO = "sharp_auto"
    SHARP = "sharp"
    LAYERED_INPAINT = "layered_inpaint"


class JobParams(BaseModel):
    widthIn: float = Field(default=6.0, gt=0, le=24)
    heightIn: float = Field(default=4.0, gt=0, le=24)
    dpi: int = Field(default=600, ge=150, le=2400)
    lpi: float = Field(default=50.0, gt=1, le=300)
    views: int = Field(default=12, ge=2, le=96)
    lensOrientation: LensOrientation = LensOrientation.VERTICAL
    colorMode: ColorMode = ColorMode.COLOR
    layout: LayoutMode = LayoutMode.ONE_UP
    viewBackend: ViewBackend = ViewBackend.THREE_D_PHOTO_INPAINTING
    parallaxPct: float = Field(default=0.0025, ge=0, le=0.20)
    secondParallaxPct: float = Field(default=0.0025, ge=0, le=0.20)
    convergence: float = Field(default=0.5, ge=0, le=1)
    maxParallaxPx: float = Field(default=0.0, ge=0, le=400)
    phaseOffsetPx: float = Field(default=0.0)
    viewOrder: ViewOrder = ViewOrder.NORMAL
    invertGeometry: bool = False
    inpaintHiddenRegions: bool = False

    @model_validator(mode="before")
    @classmethod
    def fill_geometry_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        values = dict(data)
        dpi = int(values.get("dpi", 600))
        lpi = float(values.get("lpi", 50.0))
        width_px = float(values.get("widthIn", 6.0)) * dpi

        if "views" not in values:
            values["views"] = recommended_view_count(dpi, lpi)

        if "parallaxPct" not in values and "parallaxPx" in values:
            values["parallaxPct"] = float(values["parallaxPx"]) / max(width_px, 1.0)
        if "secondParallaxPct" not in values and "secondParallaxPx" in values:
            values["secondParallaxPct"] = float(values["secondParallaxPx"]) / max(width_px, 1.0)

        return values

    @field_validator("widthIn", "heightIn", "lpi", "parallaxPct", "secondParallaxPct", "convergence", "maxParallaxPx", "phaseOffsetPx")
    @classmethod
    def round_float(cls, value: float) -> float:
        return float(value)


class AssetLinks(BaseModel):
    source: str | None = None
    geometry: str | None = None
    cleanPlate: str | None = None
    scene: str | None = None
    interlaced: str | None = None
    interlacedSecond: str | None = None
    printPdf: str | None = None
    calibrationPdf: str | None = None
    views: list[str] = Field(default_factory=list)


class TelemetryEvent(BaseModel):
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    label: str
    detail: str | None = None
    progress: float | None = None


class JobManifest(BaseModel):
    id: str
    status: JobStatus = JobStatus.CREATED
    activeStage: ActiveStage = ActiveStage.IDLE
    activeStep: str | None = None
    params: JobParams = Field(default_factory=JobParams)
    assets: AssetLinks = Field(default_factory=AssetLinks)
    reconstructionBackend: str | None = None
    reconstructionMessage: str | None = None
    progressLabel: str | None = None
    progressDetail: str | None = None
    progress: float | None = Field(default=None, ge=0, le=100)
    telemetry: list[TelemetryEvent] = Field(default_factory=list)
    widthPx: int | None = None
    heightPx: int | None = None
    pitchPx: float | None = None
    error: str | None = None
    createdAt: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updatedAt: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def touch(self) -> None:
        self.updatedAt = datetime.now(timezone.utc)

    def record_progress(self, label: str, progress: float | None = None, detail: str | None = None) -> None:
        self.progressLabel = label
        self.progressDetail = detail
        self.progress = progress
        self.telemetry.append(TelemetryEvent(label=label, detail=detail, progress=progress))
        self.telemetry = self.telemetry[-80:]


class JobResponse(JobManifest):
    pass


class StageRequest(BaseModel):
    params: JobParams | None = None
    sync: bool = False


class ErrorResponse(BaseModel):
    detail: str


def manifest_path(job_dir: Path) -> Path:
    return job_dir / "manifest.json"


def manifest_to_json(manifest: JobManifest) -> str:
    return manifest.model_dump_json(indent=2)


def manifest_from_json(payload: str | bytes | dict[str, Any]) -> JobManifest:
    if isinstance(payload, dict):
        return JobManifest.model_validate(payload)
    return JobManifest.model_validate_json(payload)
