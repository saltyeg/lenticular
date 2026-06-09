from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.models import JobManifest, JobParams, LayoutMode, ViewBackend
from app.pipeline import export_calibration_pdf, export_pdf, generate_views, interlace, reconstruct_scene
from app.storage import job_dir, save_manifest, update_geometry
from app.view_synthesis import parallax_fraction_to_px


def _make_job(tmp_path: Path, monkeypatch) -> JobManifest:
    monkeypatch.setattr("app.config.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.storage.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.pipeline.job_dir", lambda job_id: tmp_path / job_id)

    params = JobParams(widthIn=0.5, heightIn=0.375, dpi=160, lpi=20, views=4, maxParallaxPx=3, viewBackend=ViewBackend.LAYERED_INPAINT)
    job = JobManifest(id="integration_job", params=params)
    update_geometry(job)
    directory = job_dir(job.id)
    (directory / "views").mkdir(parents=True)
    Image.linear_gradient("L").resize((80, 60)).convert("RGB").save(directory / "source.png")
    save_manifest(job)
    return job


def test_full_pipeline_assets_and_dimensions(tmp_path, monkeypatch) -> None:
    job = _make_job(tmp_path, monkeypatch)

    job = reconstruct_scene(job)
    job = generate_views(job)
    job = interlace(job)
    job = export_pdf(job)
    job = export_calibration_pdf(job)

    directory = job_dir(job.id)
    assert (directory / "geometry.png").exists()
    assert (directory / "clean_plate.png").exists()
    assert (directory / "views" / "view_000.png").exists()
    assert (directory / "views" / "view_003.png").exists()
    assert (directory / "interlaced.png").exists()
    assert (directory / "print.pdf").exists()
    assert (directory / "calibration.pdf").exists()

    with Image.open(directory / "interlaced.png") as image:
        assert image.size == (80, 60)

    assert job.status == "exported"
    assert job.assets.printPdf is not None
    assert job.assets.calibrationPdf is not None
    assert job.progressLabel == "Calibration ready"
    assert job.progress is not None and job.progress >= 99
    assert any(event.label == "Rendering layered views" for event in job.telemetry)


def test_two_up_export_creates_second_depth_panel(tmp_path, monkeypatch) -> None:
    job = _make_job(tmp_path, monkeypatch)
    job.params.layout = LayoutMode.TWO_UP
    job.params.parallaxPct = 0.0025
    job.params.secondParallaxPct = 0.0025

    job = reconstruct_scene(job)
    job = generate_views(job)
    job = interlace(job)
    job = export_pdf(job)

    directory = job_dir(job.id)
    assert (directory / "interlaced.png").exists()
    assert (directory / "interlaced_second.png").exists()
    assert (directory / "views_second" / "view_000.png").exists()
    assert job.assets.interlacedSecond == f"/api/jobs/{job.id}/assets/interlaced_second.png"


def test_parallax_fraction_converts_to_print_width_pixels_and_optional_cap() -> None:
    assert parallax_fraction_to_px(0.0025, 3600, 0) == 9
    assert parallax_fraction_to_px(0.0025, 3600, 6) == 6
    assert parallax_fraction_to_px(0.10, 3600, 300) == 300
