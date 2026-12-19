"""Viewport sampling for vector gradient-field arrows (image coordinates)."""

from __future__ import annotations

import numpy as np

from contour._native import backend

DEFAULT_VIEW_STEP_PX = 18.0
DEFAULT_ARROW_LENGTH_VIEW_PX = 14.0
DEFAULT_MIN_MAGNITUDE_FRACTION = 0.08
DEFAULT_MAX_ARROWS = 2500

ArrowSample = tuple[float, float, float, float]


def gradient_sample_step_image_px(
    scene_units_per_view_px: float,
    view_step_px: float = DEFAULT_VIEW_STEP_PX,
) -> float:
    """Image-space grid step for a viewport spacing of ``view_step_px`` screen pixels."""
    return max(float(view_step_px), 1e-6) * max(float(scene_units_per_view_px), 1e-12)


def sample_gradient_field_arrows(
    gradient_x: np.ndarray,
    gradient_y: np.ndarray,
    visible_rect: tuple[float, float, float, float],
    scene_units_per_view_px: float,
    *,
    view_step_px: float = DEFAULT_VIEW_STEP_PX,
    arrow_length_view_px: float = DEFAULT_ARROW_LENGTH_VIEW_PX,
    min_magnitude_fraction: float = DEFAULT_MIN_MAGNITUDE_FRACTION,
    max_arrows: int = DEFAULT_MAX_ARROWS,
    peak_magnitude: float | None = None,
) -> list[ArrowSample]:
    """Sample Sobel ``gx``/``gy`` on a viewport-spaced grid.

    ``scene_units_per_view_px`` is image/scene pixels per view pixel (``1 / zoom``).
    Each returned ``(x, y, dx, dy)`` is in scene/image coordinates; ``(dx, dy)`` has
    length ``arrow_length_view_px * scene_units_per_view_px``.
    """
    gx = np.asarray(gradient_x)
    gy = np.asarray(gradient_y)
    if gx.ndim != 2 or gy.shape != gx.shape or gx.size == 0:
        return []
    return backend.gradient_arrows(
        np.asarray(gx, dtype=np.float64),
        np.asarray(gy, dtype=np.float64),
        visible_rect,
        (scene_units_per_view_px, view_step_px, arrow_length_view_px, min_magnitude_fraction, max_arrows),
        peak_magnitude,
    )


def peak_gradient_magnitude(gradient_x: np.ndarray, gradient_y: np.ndarray) -> float:
    return backend.gradient_peak(np.asarray(gradient_x, dtype=np.float64), np.asarray(gradient_y, dtype=np.float64))
