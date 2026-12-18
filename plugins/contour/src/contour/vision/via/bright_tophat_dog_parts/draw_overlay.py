"""bright_tophat_dog: draw overlay."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from contour._native import backend as _native


def _as_gray_f32(image: np.ndarray) -> np.ndarray:
    return _native.bright_gray_f32(image)


def _paint_score_disk(
    image: np.ndarray,
    center: tuple[float, float],
    radius: float,
    value: float,
    scale_max: float,
) -> None:
    return _native.bright_paint(image, center, radius, value, scale_max)


def _normalize_u8(gray: np.ndarray) -> np.ndarray:
    return _native.bright_normalize(gray)


def _normalize_response(response: np.ndarray) -> np.ndarray:
    return _native.bright_response(response)


def _normalize_metal_constraint_mode(value: Any) -> str:
    return _native.bright_mode(value)


def _draw_overlay(
    gray: np.ndarray,
    candidates: list[BrightViaDetection],
    cfg: BrightViaDetectorConfig,
    *,
    show_rejected: bool | None = None,
) -> np.ndarray:
    return _native.bright_overlay(gray, candidates, cfg, show_rejected)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import BrightViaDetection
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
