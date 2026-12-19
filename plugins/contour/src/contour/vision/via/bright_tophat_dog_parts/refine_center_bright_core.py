"""bright_tophat_dog: refine center bright core."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native


def _stage1_raw_candidates(
    *,
    gray_u8: np.ndarray,
    tophat_u8: np.ndarray,
    dog_u8: np.ndarray,
    matched_u8: np.ndarray,
    tophat_mask: np.ndarray,
    dog_mask: np.ndarray,
    matched_mask: np.ndarray,
    via_mask: np.ndarray,
    cfg: BrightViaDetectorConfig,
    min_area: float,
    max_area: float,
) -> list[_RawStage1]:
    return _native.bright_stage1(
        (gray_u8, tophat_u8, dog_u8, matched_u8),
        (tophat_mask, dog_mask, matched_mask, via_mask),
        cfg,
        (min_area, max_area),
    )


def _contours_from_mask(via_mask: np.ndarray, min_area: float, max_area: float) -> list[tuple[np.ndarray, str]]:
    return _native.bright_contours(via_mask, min_area, max_area)


def _raw_from_contour(
    contour: np.ndarray,
    tophat_f32: np.ndarray,
    dog_f32: np.ndarray,
    tag: str,
    pi_v: float,
) -> _RawStage1 | None:
    return _native.bright_raw_contour(contour, tophat_f32, dog_f32, tag, pi_v)


def _raw_from_peak(
    cx: float,
    cy: float,
    val: float,
    _response: np.ndarray,
    label: str,
    cfg: BrightViaDetectorConfig,
    min_area: float,
    max_area: float,
    pi_v: float,
) -> _RawStage1 | None:
    return _native.bright_raw_peak((cx, cy, val), _response, label, cfg, (min_area, max_area), pi_v)


def _contour_center_from_rect(
    contour: np.ndarray, x_coord: int, y_coord: int, width: int, height: int
) -> tuple[float, float]:
    return _native.bright_contour_center(contour, x_coord, y_coord, width, height)


def _contour_geometry_center(raw: _RawStage1) -> tuple[float, float]:
    return _native.bright_geometry_center(raw)


def _refine_center_on_bright_core(
    gray_f32: np.ndarray, center: tuple[float, float], diameter: float
) -> tuple[float, float]:
    return _native.bright_refine(gray_f32, center, diameter)


def _fixed_size_bbox(center: tuple[float, float], diameter: float, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    return _native.bright_fixed_bbox(center, diameter, shape)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import _RawStage1
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
