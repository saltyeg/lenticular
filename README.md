# Lenticular Print POC

Local proof-of-concept for turning one uploaded image into a calibrated lenticular print file.

Pipeline:

```text
single image -> SHARP/local reconstruction -> synthesized views -> lenticular interlace -> exact-size PNG/PDF
```

Default demo settings:

- 6 x 4 inches
- 600 DPI
- 50.01 LPI
- 24 views
- vertical lenses
- color output
- one-up PDF

## Local Setup

Backend:

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
./scripts/install_sharp_mac.sh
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
export LENTICULAR_VIEW_BACKEND=sharp_auto
```

`sharp_auto` tries Apple SHARP first. When SHARP is installed, the backend predicts `scene.ply` and renders the numbered lenticular views with a local CPU point-splat renderer. This avoids Apple SHARP's CUDA-only video renderer while still using the SHARP reconstruction.

If SHARP is not installed or fails locally, `sharp_auto` falls back to:

```bash
export LENTICULAR_VIEW_BACKEND=layered_inpaint
```

The fallback creates:

- `geometry.png`: local scene-geometry preview.
- `clean_plate.png`: OpenCV-inpainted estimate of hidden regions.
- `views/view_###.png`: deterministic view stack for interlacing.

Strict SHARP mode is available:

```bash
export LENTICULAR_VIEW_BACKEND=sharp
```

In strict mode, jobs fail instead of falling back if SHARP is unavailable.

Useful SHARP settings:

```bash
export LENTICULAR_SHARP_DEVICE=auto
export LENTICULAR_SHARP_INTERNAL_RES=1536
export LENTICULAR_SHARP_RENDER_MAX_POINTS=900000
```

The first SHARP job downloads Apple's checkpoint from the official model URL.
The public SHARP checkpoint expects `1536 x 1536` internal inference resolution; lower values can cause tensor shape errors inside the model.

## Print Notes

- Download the generated PDF and print at 100% scale.
- Disable "fit to page" and printer scaling.
- Use the generated calibration PDF first.
- The screen previews are approximate; the PDF/PNG output is the print source of truth.
- In two-up layout, the PDF renders two panels from the same source image using separate parallax values. The default test pair is `7px` and `12px`.
- Parallax values are capped by `Max px`. For example, parallax `30` with `Max px` `24` produces about 24px maximum view displacement.

## Tests

```bash
cd backend
source .venv/bin/activate
pip install -e ".[test]"
pytest
```
