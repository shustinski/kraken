"""bright_tophat_dog: via matched filter kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native


def radial_symmetry_score(gray: np.ndarray, cx: float, cy: float, radius: float) -> float:
    return _native.bright_radial(gray, cx, cy, radius)


def _radial_symmetry_score_f32(data: np.ndarray, cx: float, cy: float, radius: float) -> float:
    return _native.bright_radial_f32(data, cx, cy, radius)


def edge_likeness_score(gray: np.ndarray, cx: float, cy: float, radius: float) -> float:
    return _native.bright_edge(gray, cx, cy, radius)


def _edge_likeness_score_f32(data: np.ndarray, cx: float, cy: float, radius: float) -> float:
    return _native.bright_edge_f32(data, cx, cy, radius)


def line_likeness_score(gray: np.ndarray, cx: float, cy: float, radius: float) -> float:
    return _native.bright_line(gray, cx, cy, radius)


def _line_likeness_score_f32(data: np.ndarray, cx: float, cy: float, radius: float) -> float:
    return _native.bright_line_f32(data, cx, cy, radius)


def bright_center_score(gray: np.ndarray, center: tuple[float, float], diameter: float) -> float:
    return _native.bright_center(gray, center, diameter)


def _bright_center_score_f32(data: np.ndarray, center: tuple[float, float], diameter: float) -> float:
    return _native.bright_center_f32(data, center, diameter)


def center_mean_score(gray: np.ndarray, center: tuple[float, float], diameter: float) -> float:
    return _native.bright_mean(gray, center, diameter)


def _center_mean_score_f32(data: np.ndarray, center: tuple[float, float], diameter: float) -> float:
    return _native.bright_mean_f32(data, center, diameter)


def mask_fraction(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    return _native.bright_mask_fraction(mask, bbox)


def suppress_close_points(detections: list[BrightViaDetection], distance: int) -> list[BrightViaDetection]:
    return _native.bright_suppress(detections, distance)


def _preprocess(gray: np.ndarray, cfg: BrightViaDetectorConfig) -> np.ndarray:
    return _native.bright_preprocess(gray, cfg)


def _white_tophat(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    return _native.bright_tophat(gray, kernel_size)


def _dog_response(gray: np.ndarray, sigma_small: float, sigma_large: float) -> np.ndarray:
    return _native.bright_dog(gray, sigma_small, sigma_large)


def _via_matched_filter_kernel(diameter: float) -> np.ndarray:
    return _native.bright_kernel(diameter)


def _via_matched_filter_response(processed: np.ndarray, diameter: float) -> np.ndarray:
    return _native.bright_matched(processed, diameter)


def _percentile_mask(response: np.ndarray, percentile: float) -> np.ndarray:
    return _native.bright_percentile(response, percentile)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import BrightViaDetection
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
