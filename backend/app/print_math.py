from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PrintGeometry:
    width_px: int
    height_px: int
    pitch_px: float


def print_geometry(width_in: float, height_in: float, dpi: int, lpi: float) -> PrintGeometry:
    return PrintGeometry(
        width_px=round(width_in * dpi),
        height_px=round(height_in * dpi),
        pitch_px=dpi / lpi,
    )


def recommended_view_count(dpi: float, lpi: float) -> int:
    return max(2, round(dpi / lpi))


def axis_view_map(axis_length: int, pitch_px: float, view_count: int, phase_offset_px: float = 0.0, reversed_order: bool = False) -> np.ndarray:
    axis = np.arange(axis_length, dtype=np.float64)
    fractional = np.mod((axis + phase_offset_px) / pitch_px, 1.0)
    view_map = np.floor(fractional * view_count).astype(np.int32)
    view_map = np.clip(view_map, 0, view_count - 1)
    if reversed_order:
        view_map = (view_count - 1) - view_map
    return view_map
