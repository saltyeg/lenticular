from __future__ import annotations

import math

import numpy as np

from app.models import ColorMode, JobManifest, JobParams, LensOrientation, ViewOrder
from app.pipeline import interlace
from app.print_math import axis_view_map, print_geometry, recommended_view_count
from app.storage import job_dir, save_manifest, update_geometry
from PIL import Image


def test_print_geometry_6x4_at_600_and_1200() -> None:
    at_600 = print_geometry(6, 4, 600, 50.01)
    assert at_600.width_px == 3600
    assert at_600.height_px == 2400
    assert math.isclose(at_600.pitch_px, 11.99760047990402)

    at_1200 = print_geometry(6, 4, 1200, 50.01)
    assert at_1200.width_px == 7200
    assert at_1200.height_px == 4800
    assert math.isclose(at_1200.pitch_px, 23.99520095980804)


def test_recommended_view_count_matches_lens_pitch() -> None:
    assert recommended_view_count(600, 50) == 12
    assert recommended_view_count(600, 60) == 10


def test_job_params_default_views_follow_dpi_over_lpi() -> None:
    params = JobParams.model_validate({"dpi": 600, "lpi": 60})
    assert params.views == 10
    assert params.parallaxPct == 0.0025
    assert params.maxParallaxPx == 0


def test_axis_view_map_uses_decimal_pitch_and_phase() -> None:
    view_map = axis_view_map(axis_length=20, pitch_px=600 / 50.01, view_count=4)
    assert view_map[0] == 0
    assert view_map[3] == 1
    assert view_map[6] == 2
    assert view_map[9] == 3
    assert view_map[12] == 0

    reversed_map = axis_view_map(axis_length=20, pitch_px=600 / 50.01, view_count=4, reversed_order=True)
    assert reversed_map[0] == 3
    assert reversed_map[3] == 2


def test_interlace_synthetic_views_vertical_and_grayscale(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("app.config.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.storage.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.pipeline.job_dir", lambda job_id: tmp_path / job_id)

    params = JobParams(
        widthIn=0.08,
        heightIn=0.08,
        dpi=150,
        lpi=12.5,
        views=4,
        lensOrientation=LensOrientation.VERTICAL,
        colorMode=ColorMode.GRAYSCALE,
    )
    job = JobManifest(id="test_job", params=params)
    update_geometry(job)
    directory = job_dir(job.id)
    (directory / "views").mkdir(parents=True)
    colors = [(0, 0, 0), (85, 85, 85), (170, 170, 170), (255, 255, 255)]
    for index, color in enumerate(colors):
        Image.new("RGB", (12, 12), color).save(directory / "views" / f"view_{index:03d}.png")
    job.assets.views = [f"/api/jobs/{job.id}/assets/views/view_{index:03d}.png" for index in range(4)]
    save_manifest(job)

    result = interlace(job)
    assert result.status == "interlaced_ready"
    with Image.open(directory / "interlaced.png") as image:
        assert image.mode == "L"
        assert image.size == (12, 12)
        row = np.asarray(image)[0]
        assert row[0] == 0
        assert row[3] == 85
        assert row[6] == 170
        assert row[9] == 255


def test_interlace_reversed_horizontal(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("app.config.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.storage.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.pipeline.job_dir", lambda job_id: tmp_path / job_id)

    params = JobParams(
        widthIn=0.08,
        heightIn=0.08,
        dpi=150,
        lpi=12.5,
        views=2,
        lensOrientation=LensOrientation.HORIZONTAL,
        viewOrder=ViewOrder.REVERSED,
        colorMode=ColorMode.COLOR,
    )
    job = JobManifest(id="test_job_h", params=params)
    update_geometry(job)
    directory = job_dir(job.id)
    (directory / "views").mkdir(parents=True)
    Image.new("RGB", (12, 12), (10, 0, 0)).save(directory / "views" / "view_000.png")
    Image.new("RGB", (12, 12), (200, 0, 0)).save(directory / "views" / "view_001.png")
    job.assets.views = ["/views/0", "/views/1"]
    save_manifest(job)

    interlace(job)
    with Image.open(directory / "interlaced.png") as image:
        pixels = np.asarray(image)
        assert pixels[0, 0, 0] == 200
        assert pixels[6, 0, 0] == 10
