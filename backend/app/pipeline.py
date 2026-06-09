from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from .models import ColorMode, JobManifest, JobStatus, LayoutMode, LensOrientation, ViewOrder
from .print_math import axis_view_map, print_geometry
from .storage import job_dir, save_manifest, update_geometry
from .view_synthesis import parallax_fraction_to_px, view_synthesizer


def source_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "source.png"


def geometry_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "geometry.png"


def clean_plate_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "clean_plate.png"


def scene_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "scene.ply"


def interlaced_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "interlaced.png"


def interlaced_second_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "interlaced_second.png"


def print_pdf_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "print.pdf"


def calibration_pdf_path(job: JobManifest) -> Path:
    return job_dir(job.id) / "calibration.pdf"


def view_path(job: JobManifest, index: int) -> Path:
    return _view_path(job, index, "views")


def _view_path(job: JobManifest, index: int, views_dir_name: str) -> Path:
    return job_dir(job.id) / views_dir_name / f"view_{index:03d}.png"


def _progress(job: JobManifest, label: str, progress: float | None = None, detail: str | None = None) -> None:
    job.record_progress(label, progress, detail)
    save_manifest(job)


def reconstruct_scene(job: JobManifest) -> JobManifest:
    update_geometry(job)
    _progress(job, "Preparing reconstruction", 5, "Creating geometry preview and hidden-region clean plate.")
    result = view_synthesizer.reconstruct(
        job,
        source_path(job),
        geometry_path(job),
        clean_plate_path(job),
        scene_path(job),
        progress=lambda label, progress=None, detail=None: _progress(job, label, progress, detail),
    )
    job.reconstructionBackend = result.backend
    job.reconstructionMessage = result.message
    job.status = JobStatus.RECONSTRUCTED
    job.assets.geometry = f"/api/jobs/{job.id}/assets/geometry.png"
    job.assets.cleanPlate = f"/api/jobs/{job.id}/assets/clean_plate.png"
    if scene_path(job).exists():
        job.assets.scene = f"/api/jobs/{job.id}/assets/scene.ply"
    _progress(job, "Reconstruction complete", 45, result.message)
    return save_manifest(job)


def _generate_views_to_dir(job: JobManifest, parallax_fraction: float, views_dir_name: str) -> list[str]:
    if not geometry_path(job).exists():
        job = reconstruct_scene(job)
    update_geometry(job)
    directory = job_dir(job.id)
    views_dir = directory / views_dir_name
    base_progress = 46 if views_dir_name == "views" else 70
    parallax_px = parallax_fraction_to_px(parallax_fraction, job.widthPx, job.params.maxParallaxPx)
    _progress(job, "Rendering views", base_progress, f"Rendering {job.params.views} views into {views_dir_name} with {parallax_px:.1f}px parallax.")
    paths = view_synthesizer.generate_views(
        job,
        source_path(job),
        geometry_path(job),
        clean_plate_path(job),
        scene_path(job),
        views_dir,
        parallax_px,
        progress=lambda label, progress=None, detail=None: _progress(job, label, progress, detail),
        progress_start=base_progress,
        progress_end=68 if views_dir_name == "views" else 78,
    )
    view_urls = [f"/api/jobs/{job.id}/assets/{views_dir_name}/{path.name}" for path in paths]

    return view_urls


def generate_views(job: JobManifest) -> JobManifest:
    view_urls = _generate_views_to_dir(job, job.params.parallaxPct, "views")
    job.status = JobStatus.VIEWS_READY
    job.assets.views = view_urls
    _progress(job, "Views ready", 68, f"Rendered {len(view_urls)} views.")
    return save_manifest(job)


def _interlace_from_views(job: JobManifest, views_dir_name: str, output_path: Path) -> None:
    geometry = print_geometry(job.params.widthIn, job.params.heightIn, job.params.dpi, job.params.lpi)
    width, height = geometry.width_px, geometry.height_px
    output = np.zeros((height, width, 3), dtype=np.uint8)
    reversed_order = job.params.viewOrder == ViewOrder.REVERSED

    if job.params.lensOrientation == LensOrientation.VERTICAL:
        view_map = axis_view_map(width, geometry.pitch_px, job.params.views, job.params.phaseOffsetPx, reversed_order)
        for view_index in range(job.params.views):
            columns = view_map == view_index
            if not bool(columns.any()):
                continue
            with Image.open(_view_path(job, view_index, views_dir_name)) as image:
                view = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)
            output[:, columns, :] = view[:, columns, :]
    else:
        view_map = axis_view_map(height, geometry.pitch_px, job.params.views, job.params.phaseOffsetPx, reversed_order)
        for view_index in range(job.params.views):
            rows = view_map == view_index
            if not bool(rows.any()):
                continue
            with Image.open(_view_path(job, view_index, views_dir_name)) as image:
                view = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)
            output[rows, :, :] = view[rows, :, :]

    image = Image.fromarray(output, mode="RGB")
    if job.params.colorMode == ColorMode.GRAYSCALE:
        image = image.convert("L")
    image.save(output_path, dpi=(job.params.dpi, job.params.dpi))


def interlace(job: JobManifest) -> JobManifest:
    if len(job.assets.views) != job.params.views or not view_path(job, 0).exists():
        job = generate_views(job)
    update_geometry(job)
    _progress(job, "Interlacing", 80, "Combining rendered views using the selected LPI, DPI, phase, and lens orientation.")
    _interlace_from_views(job, "views", interlaced_path(job))
    job.status = JobStatus.INTERLACED_READY
    job.assets.interlaced = f"/api/jobs/{job.id}/assets/interlaced.png"
    _progress(job, "Interlace ready", 86, "Print-size interlaced PNG is ready.")
    return save_manifest(job)


def _draw_trim_marks(pdf: canvas.Canvas, x: float, y: float, width: float, height: float) -> None:
    mark = 0.15 * inch
    gap = 0.04 * inch
    pdf.setStrokeColorRGB(0, 0, 0)
    pdf.setLineWidth(0.3)
    corners = [
        (x, y),
        (x + width, y),
        (x, y + height),
        (x + width, y + height),
    ]
    for cx, cy in corners:
        h_sign = -1 if cx == x else 1
        v_sign = -1 if cy == y else 1
        pdf.line(cx + h_sign * gap, cy, cx + h_sign * mark, cy)
        pdf.line(cx, cy + v_sign * gap, cx, cy + v_sign * mark)


def _draw_scale_ruler(pdf: canvas.Canvas, x: float, y: float) -> None:
    pdf.setFont("Helvetica", 7)
    pdf.setLineWidth(0.4)
    pdf.rect(x, y, inch, 0.18 * inch)
    pdf.drawString(x, y + 0.22 * inch, "1 inch scale check")


def _panel_positions(page_width: float, page_height: float, panel_width: float, panel_height: float, layout: LayoutMode) -> list[tuple[float, float]]:
    margin = 0.35 * inch
    gap = 0.25 * inch
    if layout == LayoutMode.TWO_UP:
        if panel_width <= page_width - (2 * margin) and (2 * panel_height + gap) <= page_height - (2 * margin):
            x = (page_width - panel_width) / 2
            total_height = (2 * panel_height) + gap
            y0 = (page_height - total_height) / 2
            return [(x, y0), (x, y0 + panel_height + gap)]
        if (2 * panel_width + gap) <= page_width - (2 * margin) and panel_height <= page_height - (2 * margin):
            total_width = (2 * panel_width) + gap
            x0 = (page_width - total_width) / 2
            y = (page_height - panel_height) / 2
            return [(x0, y), (x0 + panel_width + gap, y)]
    return [((page_width - panel_width) / 2, (page_height - panel_height) / 2)]


def export_pdf(job: JobManifest) -> JobManifest:
    update_geometry(job)
    if not interlaced_path(job).exists():
        job = interlace(job)
    _progress(job, "Exporting print PDF", 88, "Placing the interlaced image at exact physical size on a letter page.")
    page_width, page_height = letter
    panel_width = job.params.widthIn * inch
    panel_height = job.params.heightIn * inch
    pdf = canvas.Canvas(str(print_pdf_path(job)), pagesize=letter)
    panel_paths = [interlaced_path(job)]
    positions = _panel_positions(page_width, page_height, panel_width, panel_height, job.params.layout)

    if job.params.layout == LayoutMode.TWO_UP and len(positions) > 1:
        _progress(job, "Rendering second panel", 70, "Two-up layout needs a second view stack with the second parallax setting.")
        _generate_views_to_dir(job, job.params.secondParallaxPct, "views_second")
        _progress(job, "Interlacing second panel", 79, "Creating the second interlaced panel.")
        _interlace_from_views(job, "views_second", interlaced_second_path(job))
        job.assets.interlacedSecond = f"/api/jobs/{job.id}/assets/interlaced_second.png"
        panel_paths.append(interlaced_second_path(job))

    for index, (x, y) in enumerate(positions):
        reader = ImageReader(str(panel_paths[min(index, len(panel_paths) - 1)]))
        pdf.drawImage(reader, x, y, width=panel_width, height=panel_height, preserveAspectRatio=False, mask=None)
        _draw_trim_marks(pdf, x, y, panel_width, panel_height)
        if job.params.layout == LayoutMode.TWO_UP:
            parallax = job.params.parallaxPct if index == 0 else job.params.secondParallaxPct
            parallax_px = parallax_fraction_to_px(parallax, job.widthPx, job.params.maxParallaxPx)
            pdf.setFont("Helvetica", 6)
            pdf.drawString(x, max(0.12 * inch, y - 0.13 * inch), f"parallax {parallax:.3f} ({parallax_px:.0f}px)")

    pdf.setFont("Helvetica", 8)
    pdf.drawString(0.35 * inch, 0.35 * inch, "Print at 100% scale. Disable fit-to-page. Final image is exact-size.")
    parallax_px = parallax_fraction_to_px(job.params.parallaxPct, job.widthPx, job.params.maxParallaxPx)
    depth_label = f"parallax {job.params.parallaxPct:.3f} ({parallax_px:.0f}px)"
    if job.params.layout == LayoutMode.TWO_UP:
        second_parallax_px = parallax_fraction_to_px(job.params.secondParallaxPct, job.widthPx, job.params.maxParallaxPx)
        depth_label = f"parallax {job.params.parallaxPct:.3f} ({parallax_px:.0f}px) / {job.params.secondParallaxPct:.3f} ({second_parallax_px:.0f}px)"
    pdf.drawString(0.35 * inch, 0.22 * inch, f"{job.params.widthIn:g}x{job.params.heightIn:g} in, {job.params.dpi} DPI, {job.params.lpi:g} LPI, pitch {job.pitchPx:.4f} px, {depth_label}")
    _draw_scale_ruler(pdf, page_width - 1.45 * inch, 0.28 * inch)
    pdf.save()

    job.status = JobStatus.EXPORTED
    job.assets.printPdf = f"/api/jobs/{job.id}/assets/print.pdf"
    _progress(job, "Print PDF ready", 94, "Exact-size print PDF is ready.")
    return save_manifest(job)


def _calibration_strip(width_px: int, height_px: int, dpi: int, lpi: float, orientation: LensOrientation, phase_px: float = 0.0, reversed_order: bool = False) -> Image.Image:
    pitch = dpi / lpi
    if orientation == LensOrientation.VERTICAL:
        view_map = axis_view_map(width_px, pitch, 2, phase_px, reversed_order)
        data = np.where(view_map[None, :] == 0, 20, 235).astype(np.uint8)
        image = np.repeat(data, height_px, axis=0)
    else:
        view_map = axis_view_map(height_px, pitch, 2, phase_px, reversed_order)
        data = np.where(view_map[:, None] == 0, 20, 235).astype(np.uint8)
        image = np.repeat(data, width_px, axis=1)
    return Image.fromarray(image, mode="L").convert("RGB")


def export_calibration_pdf(job: JobManifest) -> JobManifest:
    update_geometry(job)
    _progress(job, "Creating calibration PDF", 96, "Generating pitch, phase, view-order, and ruler calibration strips.")
    directory = job_dir(job.id)
    page_width, page_height = letter
    pdf = canvas.Canvas(str(calibration_pdf_path(job)), pagesize=letter)
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(0.5 * inch, page_height - 0.55 * inch, "Lenticular calibration")
    pdf.setFont("Helvetica", 8)
    pdf.drawString(0.5 * inch, page_height - 0.72 * inch, "Print at 100% scale. Disable fit-to-page.")
    _draw_scale_ruler(pdf, page_width - 1.6 * inch, page_height - 0.82 * inch)

    strip_width_in = 5.8
    strip_height_in = 0.23
    strip_width_px = round(strip_width_in * job.params.dpi)
    strip_height_px = round(strip_height_in * job.params.dpi)
    offsets = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.01, 0.05, 0.10, 0.15, 0.20]
    y = page_height - 1.25 * inch
    for index, offset in enumerate(offsets):
        lpi = job.params.lpi + offset
        strip = _calibration_strip(strip_width_px, strip_height_px, job.params.dpi, lpi, job.params.lensOrientation)
        strip_path = directory / f"calibration_pitch_{index:02d}.png"
        strip.save(strip_path, dpi=(job.params.dpi, job.params.dpi))
        pdf.setFont("Helvetica", 7)
        pdf.drawString(0.5 * inch, y + 0.07 * inch, f"{lpi:.2f} LPI")
        pdf.drawImage(ImageReader(str(strip_path)), 1.15 * inch, y, width=strip_width_in * inch, height=strip_height_in * inch)
        y -= 0.34 * inch

    y -= 0.12 * inch
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(0.5 * inch, y, "Phase offset")
    y -= 0.3 * inch
    pitch = job.params.dpi / job.params.lpi
    for index in range(6):
        phase = pitch * index / 6.0
        strip = _calibration_strip(strip_width_px, strip_height_px, job.params.dpi, job.params.lpi, job.params.lensOrientation, phase_px=phase)
        strip_path = directory / f"calibration_phase_{index:02d}.png"
        strip.save(strip_path, dpi=(job.params.dpi, job.params.dpi))
        pdf.setFont("Helvetica", 7)
        pdf.drawString(0.5 * inch, y + 0.07 * inch, f"{phase:.2f} px")
        pdf.drawImage(ImageReader(str(strip_path)), 1.15 * inch, y, width=strip_width_in * inch, height=strip_height_in * inch)
        y -= 0.34 * inch

    y -= 0.08 * inch
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(0.5 * inch, y, "View order")
    y -= 0.3 * inch
    for index, reversed_order in enumerate([False, True]):
        label = "reversed" if reversed_order else "normal"
        strip = _calibration_strip(strip_width_px, strip_height_px, job.params.dpi, job.params.lpi, job.params.lensOrientation, reversed_order=reversed_order)
        strip_path = directory / f"calibration_order_{index:02d}.png"
        strip.save(strip_path, dpi=(job.params.dpi, job.params.dpi))
        pdf.setFont("Helvetica", 7)
        pdf.drawString(0.5 * inch, y + 0.07 * inch, label)
        pdf.drawImage(ImageReader(str(strip_path)), 1.15 * inch, y, width=strip_width_in * inch, height=strip_height_in * inch)
        y -= 0.34 * inch

    pdf.save()
    job.assets.calibrationPdf = f"/api/jobs/{job.id}/assets/calibration.pdf"
    _progress(job, "Calibration ready", 99, "Calibration PDF is ready.")
    return save_manifest(job)


def run_all(job: JobManifest) -> JobManifest:
    job = reconstruct_scene(job)
    job = generate_views(job)
    job = interlace(job)
    job = export_pdf(job)
    job = export_calibration_pdf(job)
    return job
