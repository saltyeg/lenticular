from __future__ import annotations

import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml
from PIL import Image

from .config import (
    DEPTH_ANYTHING_DEVICE,
    DEPTH_ANYTHING_MAX_SIDE,
    DEPTH_ANYTHING_MODEL_ID,
    SHARP_CHECKPOINT_URL,
    SHARP_DEVICE,
    SHARP_INTERNAL_RES,
    SHARP_RENDER_MAX_POINTS,
    THREE_D_PHOTO_LONGER_SIDE,
    THREE_D_PHOTO_PYTHON,
    THREE_D_PHOTO_RENDER_MAX_SIDE,
    THREE_D_PHOTO_RENDER_SCALE,
    THREE_D_PHOTO_REPO,
    THREE_D_PHOTO_TIMEOUT_SEC,
)
from .models import JobManifest, LensOrientation, ViewBackend


ProgressCallback = Callable[[str, float | None, str | None], None]
_DEPTH_ANYTHING_CACHE: dict[str, object] = {}


def normalize_geometry(values: np.ndarray, invert: bool = False) -> np.ndarray:
    values = values.astype(np.float32)
    finite = np.isfinite(values)
    if not bool(finite.any()):
        return np.zeros_like(values, dtype=np.float32)
    valid = values[finite]
    low, high = np.percentile(valid, [1.0, 99.0])
    if high - low < 1e-6:
        normalized = np.zeros_like(values, dtype=np.float32)
    else:
        normalized = (values - low) / (high - low)
    normalized = np.clip(normalized, 0.0, 1.0)
    return 1.0 - normalized if invert else normalized


def save_geometry_png(geometry: np.ndarray, path: Path, dpi: int) -> None:
    image = Image.fromarray(np.round(np.clip(geometry, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
    image.save(path, dpi=(dpi, dpi))


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _save_rgb(image: np.ndarray, path: Path, dpi: int) -> None:
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB").save(path, dpi=(dpi, dpi))


def _proxy_scene_geometry(image: np.ndarray, invert: bool) -> np.ndarray:
    height, width = image.shape[:2]
    y = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    center_bias = np.exp(-((x * 1.4) ** 2 + ((y - 0.45) * 1.6) ** 2))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    edges = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    edges = cv2.GaussianBlur(np.abs(edges), (0, 0), sigmaX=2.0, sigmaY=2.0)
    geometry = (0.55 * y) + (0.30 * center_bias) + (0.15 * normalize_geometry(edges))
    geometry = cv2.GaussianBlur(geometry.astype(np.float32), (0, 0), sigmaX=1.3, sigmaY=1.3)
    return normalize_geometry(geometry, invert=invert)


def _depth_device_name() -> str:
    if DEPTH_ANYTHING_DEVICE != "auto":
        return DEPTH_ANYTHING_DEVICE
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _estimate_depth_anything_geometry(image: Image.Image, invert: bool, progress: ProgressCallback | None = None) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device_name = _depth_device_name()
    cache_key = f"{DEPTH_ANYTHING_MODEL_ID}:{device_name}"
    if cache_key not in _DEPTH_ANYTHING_CACHE:
        _report(progress, "Loading Depth Anything", 9, f"Loading {DEPTH_ANYTHING_MODEL_ID} on {device_name}. First run may download model files.")
        processor = AutoImageProcessor.from_pretrained(DEPTH_ANYTHING_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_ANYTHING_MODEL_ID)
        model.to(torch.device(device_name))
        model.eval()
        _DEPTH_ANYTHING_CACHE[cache_key] = {"processor": processor, "model": model, "device": torch.device(device_name)}

    cached = _DEPTH_ANYTHING_CACHE[cache_key]
    processor = cached["processor"]  # type: ignore[index]
    model = cached["model"]  # type: ignore[index]
    device = cached["device"]  # type: ignore[index]

    rgb = image.convert("RGB")
    original_size = rgb.size
    max_side = max(rgb.size)
    if max_side > DEPTH_ANYTHING_MAX_SIDE:
        scale = DEPTH_ANYTHING_MAX_SIDE / max_side
        model_image = rgb.resize((round(rgb.width * scale), round(rgb.height * scale)), Image.Resampling.LANCZOS)
    else:
        model_image = rgb

    _report(progress, "Estimating ML depth", 10, "Running Depth Anything to create the RGB-D input for 3D Photo Inpainting.")
    inputs = processor(images=model_image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = F.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=(model_image.height, model_image.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze().detach().cpu().numpy()

    geometry = normalize_geometry(prediction.astype(np.float32), invert=invert)
    if model_image.size != original_size:
        geometry = cv2.resize(geometry, original_size, interpolation=cv2.INTER_CUBIC)
    return normalize_geometry(geometry, invert=False)


def _clean_plate(image: np.ndarray, geometry: np.ndarray, enabled: bool) -> np.ndarray:
    if not enabled:
        return image
    near_mask = (geometry > np.quantile(geometry, 0.72)).astype(np.uint8) * 255
    near_mask = cv2.morphologyEx(near_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    near_mask = cv2.dilate(near_mask, np.ones((21, 21), np.uint8), iterations=1)
    if int(near_mask.max()) == 0:
        return image
    return cv2.inpaint(image, near_mask, 5, cv2.INPAINT_TELEA)


def _inpaint_holes(image: np.ndarray, filled_mask: np.ndarray, clean_plate: np.ndarray | None = None) -> np.ndarray:
    if clean_plate is not None:
        output = image.copy()
        output[~filled_mask] = clean_plate[~filled_mask]
        missing = ~filled_mask
        if not bool(missing.any()):
            return output
        image = output
    hole_mask = (~filled_mask).astype(np.uint8) * 255
    if int(hole_mask.max()) == 0:
        return image
    return cv2.inpaint(image, hole_mask, 3, cv2.INPAINT_TELEA)


def _effective_parallax_px(parallax_px: float, max_parallax_px: float) -> float:
    if max_parallax_px <= 0:
        return max(0.0, parallax_px)
    return min(max(0.0, parallax_px), max_parallax_px)


def parallax_fraction_to_px(parallax_fraction: float, width_px: int | None, max_parallax_px: float) -> float:
    return _effective_parallax_px(max(0.0, parallax_fraction) * max(1, width_px or 1), max_parallax_px)


def _forward_warp_view(
    source: np.ndarray,
    geometry: np.ndarray,
    view_position: float,
    orientation: LensOrientation,
    parallax_px: float,
    convergence: float,
    max_parallax_px: float,
    clean_plate: np.ndarray | None,
) -> np.ndarray:
    height, width = geometry.shape
    parallax = _effective_parallax_px(parallax_px, max_parallax_px)
    displacement = (geometry - convergence) * 2.0 * parallax * view_position
    displacement = np.clip(displacement, -parallax, parallax)
    source_flat = source.reshape((-1, source.shape[2]))
    geometry_flat = geometry.reshape(-1)

    if orientation == LensOrientation.VERTICAL:
        x_axis = np.arange(width, dtype=np.float32)[None, :]
        target_x = np.rint(x_axis + displacement).astype(np.int32)
        valid = (target_x >= 0) & (target_x < width)
        target_flat_all = (np.arange(height, dtype=np.int64)[:, None] * width + target_x).reshape(-1)
    else:
        y_axis = np.arange(height, dtype=np.float32)[:, None]
        target_y = np.rint(y_axis + displacement).astype(np.int32)
        valid = (target_y >= 0) & (target_y < height)
        target_flat_all = (target_y * width + np.arange(width, dtype=np.int64)[None, :]).reshape(-1)

    valid_flat = valid.reshape(-1)
    source_indexes = np.nonzero(valid_flat)[0]
    target_indexes = target_flat_all[valid_flat]
    valid_geometry = geometry_flat[source_indexes]

    z_buffer = np.full(height * width, -np.inf, dtype=np.float32)
    np.maximum.at(z_buffer, target_indexes, valid_geometry)
    winners = valid_geometry >= (z_buffer[target_indexes] - 1e-6)

    output_flat = np.zeros_like(source_flat)
    output_flat[target_indexes[winners]] = source_flat[source_indexes[winners]]
    filled = z_buffer.reshape((height, width)) > -np.inf
    return _inpaint_holes(output_flat.reshape(source.shape), filled, clean_plate=clean_plate)


def _translate_image(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _translate_alpha(alpha: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        alpha,
        matrix,
        (alpha.shape[1], alpha.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _render_rigid_layer_view(
    source: np.ndarray,
    clean_plate: np.ndarray,
    geometry: np.ndarray,
    view_position: float,
    orientation: LensOrientation,
    parallax_px: float,
    convergence: float,
    max_parallax_px: float,
) -> np.ndarray:
    parallax = _effective_parallax_px(parallax_px, max_parallax_px)
    if parallax <= 0 or abs(view_position) < 1e-6:
        return source.copy()

    layer_count = 6
    result = clean_plate.astype(np.float32)
    depth_levels = np.linspace(0.0, 1.0, layer_count, dtype=np.float32)

    # Composite far to near. Each band translates rigidly, which avoids local
    # stretching even when the geometry estimate is imperfect.
    for index, center in enumerate(depth_levels):
        if index == 0:
            mask = geometry <= (depth_levels[0] + depth_levels[1]) * 0.5
        elif index == layer_count - 1:
            mask = geometry > (depth_levels[-2] + depth_levels[-1]) * 0.5
        else:
            low = (depth_levels[index - 1] + center) * 0.5
            high = (center + depth_levels[index + 1]) * 0.5
            mask = (geometry > low) & (geometry <= high)

        if not bool(mask.any()):
            continue

        alpha = mask.astype(np.float32)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=1.2, sigmaY=1.2)
        alpha = np.clip(alpha, 0.0, 1.0)

        displacement = float(np.clip((center - convergence) * 2.0 * parallax * view_position, -parallax, parallax))
        dx = displacement if orientation == LensOrientation.VERTICAL else 0.0
        dy = displacement if orientation == LensOrientation.HORIZONTAL else 0.0

        shifted_layer = _translate_image(source, dx, dy).astype(np.float32)
        shifted_alpha = _translate_alpha(alpha, dx, dy)[..., None]
        result = (shifted_layer * shifted_alpha) + (result * (1.0 - shifted_alpha))

    return np.clip(result, 0, 255).astype(np.uint8)


@dataclass
class ReconstructionResult:
    backend: str
    message: str


class ViewSynthesizer:
    def reconstruct(
        self,
        job: JobManifest,
        source_path: Path,
        geometry_path: Path,
        clean_plate_path: Path,
        scene_path: Path,
        progress: ProgressCallback | None = None,
    ) -> ReconstructionResult:
        _report(progress, "Analyzing image", 8, "Estimating scene geometry for preview and fallback rendering.")
        source = _load_rgb(source_path)
        try:
            with Image.open(source_path) as image:
                geometry = _estimate_depth_anything_geometry(image, invert=job.params.invertGeometry, progress=progress)
            geometry_message = "Depth Anything ML depth."
        except Exception as exc:
            geometry = _proxy_scene_geometry(source, invert=job.params.invertGeometry)
            geometry_message = f"Fallback proxy geometry because Depth Anything failed: {exc}"
            _report(progress, "Using fallback geometry", 11, geometry_message)
        _report(progress, "Inpainting hidden regions", 12, "Creating a clean plate for side-view disocclusions.")
        clean = _clean_plate(source, geometry, enabled=job.params.inpaintHiddenRegions)
        save_geometry_png(geometry, geometry_path, job.params.dpi)
        _save_rgb(clean, clean_plate_path, job.params.dpi)

        requested = job.params.viewBackend
        if requested == ViewBackend.THREE_D_PHOTO_INPAINTING:
            try:
                self._predict_3d_photo_mesh(source_path, geometry, scene_path, progress=progress)
                return ReconstructionResult(
                    backend="3d_photo_inpainting_mesh",
                    message=f"3D Photo Inpainting generated an inpainted layered mesh from {geometry_message} Print views rendered locally.",
                )
            except Exception as exc:
                return ReconstructionResult(
                    backend="layered_inpaint",
                    message=f"3D Photo Inpainting unavailable; used rigid layered fallback. Reason: {exc}",
                )

        if requested in {ViewBackend.SHARP_AUTO, ViewBackend.SHARP}:
            try:
                self._predict_sharp_scene(source_path, scene_path, progress=progress)
                return ReconstructionResult(
                    backend="sharp_cpu_splat",
                    message="SHARP scene predicted locally; numbered print views rendered with CPU point splats.",
                )
            except Exception as exc:
                if requested == ViewBackend.SHARP:
                    raise RuntimeError(f"SHARP reconstruction failed: {exc}") from exc
                return ReconstructionResult(
                    backend="layered_inpaint",
                    message=f"SHARP unavailable; used layered inpainting fallback. Reason: {exc}",
                )

        return ReconstructionResult(
            backend="layered_inpaint",
            message="Used local layered inpainting view synthesis.",
        )

    def generate_views(
        self,
        job: JobManifest,
        source_path: Path,
        geometry_path: Path,
        clean_plate_path: Path,
        scene_path: Path,
        views_dir: Path,
        parallax_px: float,
        progress: ProgressCallback | None = None,
        progress_start: float = 46,
        progress_end: float = 68,
    ) -> list[Path]:
        views_dir.mkdir(exist_ok=True)
        for path in views_dir.glob("view_*.png"):
            path.unlink()

        if scene_path.exists() and job.reconstructionBackend == "3d_photo_inpainting_mesh":
            try:
                return self._render_3d_photo_mesh_views(job, scene_path, views_dir, parallax_px, progress, progress_start, progress_end)
            except Exception as exc:
                job.reconstructionMessage = f"3D Photo mesh renderer failed; used layered fallback. Reason: {exc}"
                _report(progress, "Using fallback renderer", progress_start, job.reconstructionMessage)

        if scene_path.exists() and job.reconstructionBackend == "sharp_cpu_splat":
            try:
                return self._render_sharp_point_views(job, scene_path, views_dir, parallax_px, progress, progress_start, progress_end)
            except Exception as exc:
                job.reconstructionMessage = f"SHARP point renderer failed; used layered fallback. Reason: {exc}"
                _report(progress, "Using fallback renderer", progress_start, job.reconstructionMessage)

        return self._render_layered_views(job, source_path, geometry_path, clean_plate_path, views_dir, parallax_px, progress, progress_start, progress_end)

    def _predict_3d_photo_mesh(self, source_path: Path, geometry: np.ndarray, scene_path: Path, progress: ProgressCallback | None = None) -> None:
        repo = THREE_D_PHOTO_REPO
        if not repo.exists():
            raise RuntimeError(f"3D Photo Inpainting repo not found at {repo}.")

        required_weights = [
            repo / "checkpoints" / "edge-model.pth",
            repo / "checkpoints" / "depth-model.pth",
            repo / "checkpoints" / "color-model.pth",
        ]
        missing = [str(path.relative_to(repo)) for path in required_weights if not path.exists()]
        if missing:
            raise RuntimeError(
                "Missing 3D Photo Inpainting model weights: "
                + ", ".join(missing)
                + ". Run backend/scripts/install_3d_photo_inpainting.sh."
            )

        work_dir = scene_path.parent / "3d_photo_worker"
        image_dir = work_dir / "image"
        depth_dir = work_dir / "depth"
        mesh_dir = work_dir / "mesh"
        video_dir = work_dir / "video"
        for directory in [image_dir, depth_dir, mesh_dir, video_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        worker_image = image_dir / "source.jpg"
        with Image.open(source_path) as image:
            image.convert("RGB").save(worker_image, quality=95)

        depth_path = depth_dir / "source.npy"
        np.save(depth_path, np.clip(geometry, 0.0, 1.0).astype(np.float32))

        config_path = work_dir / "argument.yml"
        config = _three_d_photo_config(repo, image_dir, depth_dir, mesh_dir, video_dir)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))

        python_bin = THREE_D_PHOTO_PYTHON or sys.executable
        command = [
            python_bin,
            "-m",
            "app.three_d_photo_worker",
            "--repo",
            str(repo),
            "--config",
            str(config_path),
        ]
        _report(progress, "Running 3D Photo Inpainting", 16, "Generating an inpainted layered mesh from the source image and estimated depth.")
        output_tail = _run_worker_command(
            command,
            cwd=str(Path(__file__).resolve().parents[1]),
            timeout=THREE_D_PHOTO_TIMEOUT_SEC,
            progress=progress,
        )

        generated_mesh = mesh_dir / "source.ply"
        if not generated_mesh.exists():
            raise RuntimeError(f"3D Photo worker did not create {generated_mesh}. Last output: {' | '.join(output_tail[-8:])}")
        shutil.copyfile(generated_mesh, scene_path)
        _report(progress, "3D Photo mesh saved", 44, "Saved inpainted scene.ply for lenticular view rendering.")

    def _predict_sharp_scene(self, source_path: Path, scene_path: Path, progress: ProgressCallback | None = None) -> None:
        import torch
        import torch.nn.functional as F
        from sharp.models import PredictorParams, create_predictor
        from sharp.utils import io
        from sharp.utils.gaussians import save_ply, unproject_gaussians

        if SHARP_INTERNAL_RES != 1536:
            raise RuntimeError(
                "Apple SHARP's public checkpoint expects LENTICULAR_SHARP_INTERNAL_RES=1536. "
                f"Current value is {SHARP_INTERNAL_RES}."
            )

        if SHARP_DEVICE == "auto":
            if torch.cuda.is_available():
                device_name = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device_name = "mps"
            else:
                device_name = "cpu"
        else:
            device_name = SHARP_DEVICE

        device = torch.device(device_name)
        _report(progress, "Loading SHARP checkpoint", 16, "First SHARP run downloads Apple's 2.62 GB checkpoint; later runs use the local cache.")
        state_dict = torch.hub.load_state_dict_from_url(SHARP_CHECKPOINT_URL, progress=True, map_location=device)
        _report(progress, "Building SHARP model", 22, f"Loading model weights on {device_name}.")
        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(state_dict)
        predictor.eval()
        predictor.to(device)

        _report(progress, "Preprocessing for SHARP", 28, f"Resizing image to {SHARP_INTERNAL_RES} x {SHARP_INTERNAL_RES} for reconstruction.")
        image, _, focal_px = io.load_rgb(source_path)
        height, width = image.shape[:2]
        internal_shape = (SHARP_INTERNAL_RES, SHARP_INTERNAL_RES)
        image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
        disparity_factor = torch.tensor([focal_px / width], dtype=torch.float32, device=device)
        resized = F.interpolate(
            image_pt[None],
            size=(internal_shape[1], internal_shape[0]),
            mode="bilinear",
            align_corners=True,
        )

        with torch.no_grad():
            _report(progress, "Running SHARP inference", 34, "Predicting a 3D Gaussian Splat scene from the single image.")
            gaussians_ndc = predictor(resized, disparity_factor)
            _report(progress, "Converting SHARP scene", 39, "Unprojecting predicted Gaussians into a metric scene.")
            intrinsics = torch.tensor(
                [
                    [focal_px, 0, width / 2, 0],
                    [0, focal_px, height / 2, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                dtype=torch.float32,
                device=device,
            )
            intrinsics_resized = intrinsics.clone()
            intrinsics_resized[0] *= internal_shape[0] / width
            intrinsics_resized[1] *= internal_shape[1] / height
            gaussians = unproject_gaussians(
                gaussians_ndc,
                torch.eye(4, dtype=torch.float32, device=device),
                intrinsics_resized,
                internal_shape,
            )
            save_ply(gaussians, focal_px, (height, width), scene_path)
        _report(progress, "SHARP scene saved", 44, "Saved scene.ply for view rendering and download.")

    def _render_layered_views(
        self,
        job: JobManifest,
        source_path: Path,
        geometry_path: Path,
        clean_plate_path: Path,
        views_dir: Path,
        parallax_px: float,
        progress: ProgressCallback | None,
        progress_start: float,
        progress_end: float,
    ) -> list[Path]:
        _report(progress, "Loading fallback geometry", progress_start, "Loading geometry and clean plate for rigid layered rendering.")
        source = _load_rgb(source_path)
        clean = _load_rgb(clean_plate_path) if clean_plate_path.exists() else source
        with Image.open(geometry_path) as image:
            geometry = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        if geometry.shape[:2] != source.shape[:2]:
            geometry = cv2.resize(geometry, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_CUBIC)
        geometry = cv2.GaussianBlur(np.clip(geometry, 0.0, 1.0), (0, 0), sigmaX=1.0, sigmaY=1.0)

        paths: list[Path] = []
        for index, position in enumerate(_view_positions(job.params.views)):
            pct = _lerp(progress_start, progress_end, index / max(1, job.params.views))
            _report(progress, "Rendering layered views", pct, f"Rendering rigid layer view {index + 1} of {job.params.views}.")
            view = _render_rigid_layer_view(
                source,
                clean,
                geometry,
                position,
                job.params.lensOrientation,
                parallax_px,
                job.params.convergence,
                job.params.maxParallaxPx,
            )
            path = views_dir / f"view_{index:03d}.png"
            _save_rgb(view, path, job.params.dpi)
            paths.append(path)
        return paths

    def _render_sharp_point_views(
        self,
        job: JobManifest,
        scene_path: Path,
        views_dir: Path,
        parallax_px: float,
        progress: ProgressCallback | None,
        progress_start: float,
        progress_end: float,
    ) -> list[Path]:
        from plyfile import PlyData

        _report(progress, "Loading SHARP scene", progress_start, "Reading scene.ply and preparing CPU point splats.")
        ply = PlyData.read(scene_path)
        vertices = ply["vertex"]
        points = np.stack([np.asarray(vertices[name], dtype=np.float32) for name in ("x", "y", "z")], axis=1)
        colors = np.stack([np.asarray(vertices[f"f_dc_{i}"], dtype=np.float32) for i in range(3)], axis=1)
        colors = np.clip((colors * np.sqrt(1.0 / (4.0 * np.pi)) + 0.5) * 255.0, 0, 255).astype(np.uint8)
        opacity = np.asarray(vertices["opacity"], dtype=np.float32)
        alpha = 1.0 / (1.0 + np.exp(-np.clip(opacity, -20, 20)))

        if len(points) > SHARP_RENDER_MAX_POINTS:
            _report(progress, "Thinning SHARP points", progress_start + 1, f"Reducing {len(points):,} points to about {SHARP_RENDER_MAX_POINTS:,} for local CPU rendering.")
            step = int(np.ceil(len(points) / SHARP_RENDER_MAX_POINTS))
            points = points[::step]
            colors = colors[::step]
            alpha = alpha[::step]

        width, height = _read_scene_size(ply, fallback=(job.widthPx or 1, job.heightPx or 1))
        focal_px = _read_scene_focal(ply, fallback=max(width, height) * 1.15)
        target_width = job.widthPx or width
        target_height = job.heightPx or height
        scale_x = target_width / width
        scale_y = target_height / height
        focal_x = focal_px * scale_x
        focal_y = focal_px * scale_y
        cx = (width * 0.5) * scale_x
        cy = (height * 0.5) * scale_y

        z = np.clip(points[:, 2], 1e-4, None)
        convergence_z = float(np.quantile(z, np.clip(job.params.convergence, 0.05, 0.95)))
        median_z = float(np.median(z))
        parallax = _effective_parallax_px(parallax_px, job.params.maxParallaxPx)
        baseline = 0.0 if focal_x == 0 else (parallax * median_z / focal_x)
        radius = 1 if max(target_width, target_height) < 1800 else 2
        paths: list[Path] = []

        for index, position in enumerate(_view_positions(job.params.views)):
            pct = _lerp(progress_start, progress_end, index / max(1, job.params.views))
            _report(progress, "Rendering SHARP views", pct, f"Rendering view {index + 1} of {job.params.views} with CPU point splats.")
            shift = baseline * position
            if job.params.lensOrientation == LensOrientation.VERTICAL:
                x_cam = points[:, 0] - shift
                y_cam = points[:, 1]
                u = (focal_x * x_cam / z) + cx + (focal_x * shift / convergence_z)
                v = (focal_y * y_cam / z) + cy
            else:
                x_cam = points[:, 0]
                y_cam = points[:, 1] - shift
                u = (focal_x * x_cam / z) + cx
                v = (focal_y * y_cam / z) + cy + (focal_y * shift / convergence_z)
            view = _splat_points(u, v, z, colors, alpha, target_width, target_height, radius)
            path = views_dir / f"view_{index:03d}.png"
            _save_rgb(view, path, job.params.dpi)
            paths.append(path)
        return paths

    def _render_3d_photo_mesh_views(
        self,
        job: JobManifest,
        scene_path: Path,
        views_dir: Path,
        parallax_px: float,
        progress: ProgressCallback | None,
        progress_start: float,
        progress_end: float,
    ) -> list[Path]:
        views_dir.mkdir(exist_ok=True)
        _report(progress, "Loading 3D Photo mesh", progress_start, "Reading inpainted mesh and preparing local view renderer.")
        points, colors, source_width, source_height, h_fov, v_fov = _read_3d_photo_mesh(scene_path)
        if len(points) == 0:
            raise RuntimeError("3D Photo mesh contains no vertices.")

        # 3D Photo's mesh is generated at a controlled internal resolution.
        # Rendering it directly at print resolution turns sparse vertices into
        # visible columns, but rendering only at mesh size looks soft in the
        # browser preview. Render at a bounded multiple of mesh-native size;
        # the interlacer still performs the final exact-size print upscale.
        render_scale = max(1.0, THREE_D_PHOTO_RENDER_SCALE)
        print_width = float(job.widthPx or source_width)
        print_height = float(job.heightPx or source_height)
        target_width = min(int(round(source_width * render_scale)), int(print_width), THREE_D_PHOTO_RENDER_MAX_SIDE)
        target_height = min(int(round(source_height * (target_width / source_width))), int(print_height), THREE_D_PHOTO_RENDER_MAX_SIDE)
        target_width = max(source_width, target_width)
        target_height = max(source_height, target_height)
        focal_x = (target_width * 0.5) / max(np.tan(h_fov * 0.5), 1e-6)
        focal_y = (target_height * 0.5) / max(np.tan(v_fov * 0.5), 1e-6)
        cx = target_width * 0.5
        cy = target_height * 0.5
        z = np.clip(points[:, 2].astype(np.float32), 1e-4, None)
        median_z = float(np.median(z))
        convergence_z = float(np.quantile(z, np.clip(job.params.convergence, 0.05, 0.95)))
        parallax_scale = target_width / print_width
        parallax = _effective_parallax_px(parallax_px, job.params.maxParallaxPx) * parallax_scale
        baseline = 0.0 if focal_x == 0 else (parallax * median_z / focal_x)
        radius = max(1, int(round(target_width / max(source_width, 1))))
        paths: list[Path] = []

        for index, position in enumerate(_view_positions(job.params.views)):
            pct = _lerp(progress_start, progress_end, index / max(1, job.params.views))
            _report(progress, "Rendering 3D Photo views", pct, f"Rendering mesh view {index + 1} of {job.params.views}.")
            shift = baseline * position
            if job.params.lensOrientation == LensOrientation.VERTICAL:
                x_cam = points[:, 0] - shift
                y_cam = points[:, 1]
                u = (focal_x * x_cam / z) + cx + (focal_x * shift / convergence_z)
                v = (focal_y * y_cam / z) + cy
            else:
                x_cam = points[:, 0]
                y_cam = points[:, 1] - shift
                u = (focal_x * x_cam / z) + cx
                v = (focal_y * y_cam / z) + cy + (focal_y * shift / convergence_z)
            view = _splat_points(u, v, z, colors, np.ones(len(points), dtype=np.float32), target_width, target_height, radius)
            path = views_dir / f"view_{index:03d}.png"
            _save_rgb(view, path, job.params.dpi)
            paths.append(path)
        return paths


def _view_positions(view_count: int) -> list[float]:
    if view_count <= 1:
        return [0.0]
    return [-1.0 + (2.0 * index / (view_count - 1)) for index in range(view_count)]


def _report(progress: ProgressCallback | None, label: str, value: float | None, detail: str | None) -> None:
    if progress is not None:
        progress(label, value, detail)


def _run_worker_command(
    command: list[str],
    cwd: str,
    timeout: int,
    progress: ProgressCallback | None,
) -> list[str]:
    started = time.monotonic()
    output_tail: list[str] = []
    process = subprocess.Popen(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )

    assert process.stdout is not None
    try:
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            output_tail.append(line)
            output_tail = output_tail[-40:]
            lower = line.lower()
            if "smoothing depth" in lower:
                _report(progress, "3D Photo: smoothing depth", 22, "Refining the input depth before layered inpainting.")
            elif "loading inpainting models" in lower:
                _report(progress, "3D Photo: loading models", 28, "Loading edge, depth, and color inpainting networks.")
            elif "writing inpainted mesh" in lower:
                _report(progress, "3D Photo: inpainting mesh", 34, "Synthesizing hidden color/depth regions and writing the layered mesh.")
            elif "mesh ready" in lower:
                _report(progress, "3D Photo: mesh ready", 42, "The inpainted layered mesh was created successfully.")
            else:
                _report(progress, "3D Photo worker", None, line)

            if time.monotonic() - started > timeout:
                process.kill()
                raise RuntimeError(f"3D Photo worker timed out after {timeout} seconds. Last output: {' | '.join(output_tail[-8:])}")

        return_code = process.wait(timeout=5)
    except Exception:
        if process.poll() is None:
            process.kill()
        raise

    if return_code != 0:
        raise RuntimeError("3D Photo worker failed: " + " | ".join(output_tail[-8:]))
    return output_tail


def _lerp(start: float, end: float, fraction: float) -> float:
    return start + ((end - start) * max(0.0, min(1.0, fraction)))


def _three_d_photo_config(repo: Path, image_dir: Path, depth_dir: Path, mesh_dir: Path, video_dir: Path) -> dict:
    return {
        "depth_edge_model_ckpt": str(repo / "checkpoints" / "edge-model.pth"),
        "depth_feat_model_ckpt": str(repo / "checkpoints" / "depth-model.pth"),
        "rgb_feat_model_ckpt": str(repo / "checkpoints" / "color-model.pth"),
        "MiDaS_model_ckpt": str(repo / "MiDaS" / "model.pt"),
        "use_boostmonodepth": False,
        "fps": 1,
        "num_frames": 3,
        "x_shift_range": [0.0],
        "y_shift_range": [0.0],
        "z_shift_range": [0.0],
        "traj_types": ["straight-line"],
        "video_postfix": ["unused"],
        "specific": "source",
        "longer_side_len": THREE_D_PHOTO_LONGER_SIDE,
        "src_folder": str(image_dir),
        "depth_folder": str(depth_dir),
        "mesh_folder": str(mesh_dir),
        "video_folder": str(video_dir),
        "load_ply": False,
        "save_ply": True,
        "inference_video": False,
        "gpu_ids": "cpu",
        "offscreen_rendering": False,
        "img_format": ".jpg",
        "depth_format": ".npy",
        "require_midas": False,
        "depth_threshold": 0.04,
        "ext_edge_threshold": 0.002,
        "sparse_iter": 3,
        "filter_size": [7, 7, 5, 5, 5],
        "sigma_s": 4.0,
        "sigma_r": 0.5,
        "redundant_number": 12,
        "background_thickness": 50,
        "context_thickness": 100,
        "background_thickness_2": 50,
        "context_thickness_2": 50,
        "discount_factor": 1.0,
        "log_depth": True,
        "largest_size": 384,
        "depth_edge_dilate": 8,
        "depth_edge_dilate_2": 4,
        "extrapolate_border": False,
        "extrapolation_thickness": 40,
        "repeat_inpaint_edge": True,
        "crop_border": [0.03, 0.03, 0.05, 0.03],
        "anti_flickering": False,
    }


def _read_3d_photo_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, int, int, float, float]:
    from plyfile import PlyData

    ply = PlyData.read(path)
    comments = {comment.split(" ", 1)[0]: comment.split(" ", 1)[1] for comment in ply.comments if " " in comment}
    source_height = int(float(comments.get("H", "512")))
    source_width = int(float(comments.get("W", "512")))
    h_fov = float(comments.get("hFov", "0.8"))
    v_fov = float(comments.get("vFov", "0.8"))

    vertices = ply["vertex"]
    points = np.stack([np.asarray(vertices[name], dtype=np.float32) for name in ("x", "y", "z")], axis=1)
    colors = np.stack([np.asarray(vertices[name], dtype=np.float32) for name in ("red", "green", "blue")], axis=1)
    return points, np.clip(colors, 0, 255).astype(np.uint8), source_width, source_height, h_fov, v_fov


def _read_scene_size(ply, fallback: tuple[int, int]) -> tuple[int, int]:
    try:
        values = np.asarray(ply["image_size"]["image_size"], dtype=np.int32)
        return int(values[0]), int(values[1])
    except Exception:
        return fallback


def _read_scene_focal(ply, fallback: float) -> float:
    try:
        intrinsic = np.asarray(ply["intrinsic"]["intrinsic"], dtype=np.float32).reshape(3, 3)
        return float(intrinsic[0, 0])
    except Exception:
        return fallback


def _splat_points(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    colors: np.ndarray,
    alpha: np.ndarray,
    width: int,
    height: int,
    radius: int,
) -> np.ndarray:
    output_flat = np.zeros((height * width, 3), dtype=np.float32)
    z_buffer = np.full(height * width, -np.inf, dtype=np.float32)
    inv_z = 1.0 / np.clip(z, 1e-4, None)

    offsets = [(0, 0)]
    if radius >= 1:
        offsets.extend([(1, 0), (-1, 0), (0, 1), (0, -1)])
    if radius >= 2:
        offsets.extend([(1, 1), (1, -1), (-1, 1), (-1, -1), (2, 0), (-2, 0), (0, 2), (0, -2)])

    for dx, dy in offsets:
        xi = np.rint(u + dx).astype(np.int32)
        yi = np.rint(v + dy).astype(np.int32)
        valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height) & (z > 0)
        if not bool(valid.any()):
            continue
        targets = (yi[valid].astype(np.int64) * width) + xi[valid].astype(np.int64)
        valid_depth = inv_z[valid]
        np.maximum.at(z_buffer, targets, valid_depth)
        winner_mask = valid_depth >= (z_buffer[targets] - 1e-7)
        winning_targets = targets[winner_mask]
        winning_alpha = alpha[valid][winner_mask, None]
        output_flat[winning_targets] = (colors[valid][winner_mask].astype(np.float32) * winning_alpha)

    filled = z_buffer.reshape((height, width)) > -np.inf
    output = output_flat.reshape((height, width, 3)).astype(np.uint8)
    return _inpaint_holes(output, filled)


view_synthesizer = ViewSynthesizer()
