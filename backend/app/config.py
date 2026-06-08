from __future__ import annotations

import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
DATA_DIR = Path(os.getenv("LENTICULAR_DATA_DIR", ROOT_DIR / "data" / "jobs"))
VIEW_SYNTHESIS_BACKEND = os.getenv("LENTICULAR_VIEW_BACKEND", "3d_photo_inpainting")
THREE_D_PHOTO_REPO = Path(os.getenv("LENTICULAR_3D_PHOTO_REPO", BACKEND_DIR / "external" / "3d-photo-inpainting"))
THREE_D_PHOTO_PYTHON = os.getenv("LENTICULAR_3D_PHOTO_PYTHON", "")
THREE_D_PHOTO_LONGER_SIDE = int(os.getenv("LENTICULAR_3D_PHOTO_LONGER_SIDE", "768"))
THREE_D_PHOTO_TIMEOUT_SEC = int(os.getenv("LENTICULAR_3D_PHOTO_TIMEOUT_SEC", "1200"))
THREE_D_PHOTO_RENDER_SCALE = float(os.getenv("LENTICULAR_3D_PHOTO_RENDER_SCALE", "2.0"))
THREE_D_PHOTO_RENDER_MAX_SIDE = int(os.getenv("LENTICULAR_3D_PHOTO_RENDER_MAX_SIDE", "1800"))
DEPTH_ANYTHING_MODEL_ID = os.getenv("LENTICULAR_DEPTH_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf")
DEPTH_ANYTHING_MAX_SIDE = int(os.getenv("LENTICULAR_DEPTH_MAX_SIDE", "1024"))
DEPTH_ANYTHING_DEVICE = os.getenv("LENTICULAR_DEPTH_DEVICE", "auto")
SHARP_CHECKPOINT_URL = os.getenv(
    "LENTICULAR_SHARP_CHECKPOINT_URL",
    "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt",
)
SHARP_DEVICE = os.getenv("LENTICULAR_SHARP_DEVICE", "auto")
SHARP_INTERNAL_RES = int(os.getenv("LENTICULAR_SHARP_INTERNAL_RES", "1536"))
SHARP_RENDER_MAX_POINTS = int(os.getenv("LENTICULAR_SHARP_RENDER_MAX_POINTS", "900000"))

DEFAULT_MAX_UPLOAD_MB = int(os.getenv("LENTICULAR_MAX_UPLOAD_MB", "40"))
