from __future__ import annotations

import json
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image


def test_api_upload_run_all_and_asset_download(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("app.config.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.storage.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.pipeline.job_dir", lambda job_id: tmp_path / job_id)

    from app.main import app

    image = Image.linear_gradient("L").resize((160, 120)).convert("RGB")
    upload = BytesIO()
    image.save(upload, format="PNG")

    params = {
        "widthIn": 0.5,
        "heightIn": 0.375,
        "dpi": 160,
        "lpi": 20,
        "views": 4,
        "maxParallaxPx": 3,
        "viewBackend": "layered_inpaint",
    }
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs",
            data={"params": json.dumps(params)},
            files={"file": ("sample.png", upload.getvalue(), "image/png")},
        )
        assert created.status_code == 200
        job_id = created.json()["id"]

        completed = client.post(f"/api/jobs/{job_id}/run-all", json={"sync": True})
        assert completed.status_code == 200
        payload = completed.json()
        assert payload["status"] == "exported"
        assert payload["assets"]["printPdf"].endswith("/print.pdf")
        assert payload["assets"]["calibrationPdf"].endswith("/calibration.pdf")

        pdf = client.get(f"/api/jobs/{job_id}/assets/print.pdf")
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"
