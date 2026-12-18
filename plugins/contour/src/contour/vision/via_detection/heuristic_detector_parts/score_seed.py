"""heuristic_detector: score seed."""

from __future__ import annotations

import numpy as np

from contour.vision.via_detection.config import HeuristicViaDetectorConfig
from contour.vision.via_detection.heuristic_detector_parts.candidate_features import (
    PreparedHeuristicFrame,
)
from contour.vision.via_detection.result import ViaDetection


def analyze_via_at(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    config: HeuristicViaDetectorConfig,
) -> ViaDetection | None:
    """Measure one caller-supplied contact center with the heuristic scorer."""

    return analyze_vias_at(image, [(center_x, center_y)], config)[0]


def analyze_vias_at(
    image: np.ndarray,
    centers: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    config: HeuristicViaDetectorConfig,
) -> list[ViaDetection | None]:
    """Measure caller-supplied contact centers while preparing the frame once."""
    from contour._native.backend import via_analyze_centers

    return via_analyze_centers(image, centers, config)


def _prepare_heuristic_frame(
    gray: np.ndarray,
    config: HeuristicViaDetectorConfig,
) -> PreparedHeuristicFrame:
    from contour._native.backend import via_prepare_frame

    return via_prepare_frame(gray, config)


def _candidate_hypotheses(config: HeuristicViaDetectorConfig) -> list[str]:
    from contour._native.backend import via_hypotheses

    return via_hypotheses(config)


def _score_seed(
    frame: PreparedHeuristicFrame,
    seed: tuple[int, int],
    allowed_diameters: list[int],
    hypotheses: list[str],
    config: HeuristicViaDetectorConfig,
    *,
    enforce_rejections: bool = True,
) -> ViaDetection | None:
    """Score every allowed diameter for one seed and return its best candidate."""
    from contour._native.backend import via_score_seed

    return via_score_seed(frame, seed, allowed_diameters, hypotheses, config, enforce_rejections)


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    from contour._native.backend import via_gray

    return via_gray(image)


def _preprocess_denoise(g: np.ndarray, config: HeuristicViaDetectorConfig) -> np.ndarray:
    from contour._native.backend import via_denoise

    return via_denoise(g, config)


def _normalize01_to_u8(a: np.ndarray) -> np.ndarray:
    from contour._native.backend import via_normalize

    return via_normalize(a)


def _fast_percentile(values: np.ndarray, percentile: float) -> float:
    """Linear percentile without NumPy's comparatively costly quantile setup."""
    from contour._native.backend import via_percentile

    return via_percentile(values, float(percentile))


def _fast_percentile_u8(values: np.ndarray, percentile: float) -> float:
    return _fast_percentile(values, percentile)
