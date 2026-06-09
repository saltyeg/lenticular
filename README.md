# Lenticular Print POC

Local proof-of-concept for turning one uploaded image into a calibrated lenticular print file.

Pipeline:

```text
single image -> 3D Photo Inpainting mesh -> synthesized views -> lenticular interlace -> exact-size PNG/PDF
```

Default demo settings:

- 6 x 4 inches
- 600 DPI
- 50.00 LPI
- 12 views, derived from `round(DPI / LPI)`
- vertical lenses
- color output
- one-up PDF
- 9 px parallax at 6 x 4 inches / 600 DPI

## Local Setup

Backend:

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
./scripts/install_3d_photo_inpainting.sh
uvicorn app.main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

The backend root at `http://localhost:8000` returns `404`; use `http://localhost:8000/api/health` for a health check.

## Reconstruction Backends

The default renderer is:

```bash
export LENTICULAR_VIEW_BACKEND=3d_photo_inpainting
```

`3d_photo_inpainting` runs the CVPR 2020 3D Photo Inpainting method as an external mesh worker. The app provides the uploaded image plus a depth proxy, the worker generates an inpainted layered mesh `scene.ply`, and the app renders the numbered lenticular views from that mesh before interlacing.

If the worker is not installed, missing weights, or fails locally, the app falls back to:

```bash
export LENTICULAR_VIEW_BACKEND=layered_inpaint
```

The fallback creates:

- `geometry.png`: local scene-geometry preview.
- `clean_plate.png`: OpenCV-inpainted estimate of hidden regions.
- `views/view_###.png`: deterministic view stack for interlacing.

3D Photo worker setup:

```bash
cd backend
source .venv/bin/activate
./scripts/install_3d_photo_inpainting.sh
```

Useful 3D Photo settings:

```bash
export LENTICULAR_3D_PHOTO_REPO=/path/to/3d-photo-inpainting
export LENTICULAR_3D_PHOTO_PYTHON=/path/to/python
export LENTICULAR_3D_PHOTO_LONGER_SIDE=768
export LENTICULAR_3D_PHOTO_RENDER_SCALE=2.0
export LENTICULAR_3D_PHOTO_RENDER_MAX_SIDE=1800
export LENTICULAR_3D_PHOTO_TIMEOUT_SEC=1200
```

`LENTICULAR_3D_PHOTO_LONGER_SIDE` controls reconstruction resolution and has the biggest quality/runtime impact. `LENTICULAR_3D_PHOTO_RENDER_SCALE` controls how densely the generated mesh is rendered into preview/interlace views. The installer downloads only the three inpainting model weights needed for mesh generation: color, depth, and edge. The app does not use the upstream video renderer for print output.

## Print Notes

- Download the generated PDF and print at 100% scale.
- Disable "fit to page" and printer scaling.
- Use the generated calibration PDF first.
- The screen previews are approximate; the PDF/PNG output is the print source of truth.
- In two-up layout, the PDF renders two panels from the same source image using separate parallax values. The current defaults are 9 px for both panels.
- The UI slider is shown in pixels and defaults to 9 px. Internally, parallax is stored as a width fraction; for example, 9 px on a 3600px-wide print is stored as `0.0025`. `Max px cap` can optionally clamp that value; `0` disables the cap.

## Tests

```bash
cd backend
source .venv/bin/activate
pip install -e ".[test]"
pytest
```
