from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("LENTICULAR_DATA_DIR", ROOT_DIR.parent / "data" / "jobs"))
VIEW_SYNTHESIS_BACKEND = os.getenv("LENTICULAR_VIEW_BACKEND", "sharp_auto")
SHARP_CHECKPOINT_URL = os.getenv(
    "LENTICULAR_SHARP_CHECKPOINT_URL",
    "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt",
)
SHARP_DEVICE = os.getenv("LENTICULAR_SHARP_DEVICE", "auto")
SHARP_INTERNAL_RES = int(os.getenv("LENTICULAR_SHARP_INTERNAL_RES", "1536"))
SHARP_RENDER_MAX_POINTS = int(os.getenv("LENTICULAR_SHARP_RENDER_MAX_POINTS", "900000"))

DEFAULT_MAX_UPLOAD_MB = int(os.getenv("LENTICULAR_MAX_UPLOAD_MB", "40"))
MEMORY_LIMIT_GB = float(os.getenv("LENTICULAR_MEMORY_LIMIT_GB", "0"))
