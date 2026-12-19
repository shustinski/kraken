"""heuristic_detector: local structure metrics."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from contour.vision.via_detection.config import HeuristicViaDetectorConfig


def _refine_center_xy(
    gpatch: np.ndarray,
    mask_bool: np.ndarray,
    *,
    seed_x: float,
    seed_y: float,
    med: float,
    hyp: str,
) -> tuple[float, float]:
    """Centroid with positive contrast weights; falls back to binary moments."""
    from contour._native.backend import via_refine_center

    return via_refine_center(gpatch, mask_bool, float(seed_x), float(seed_y), float(med), str(hyp))


def _component_geometry_center(
    contour: np.ndarray,
    stats: np.ndarray,
    weighted_center: tuple[float, float],
) -> tuple[float, float]:
    """Center a via by shape while retaining a little sub-pixel intensity detail."""

    from contour._native.backend import via_component_center

    return via_component_center(contour, stats, weighted_center)


@lru_cache(maxsize=512)
def _coordinate_grids(shape: tuple[int, int]) -> np.ndarray:
    from contour._native.backend import via_coordinate_grids

    return via_coordinate_grids(shape)


@lru_cache(maxsize=2048)
def _annulus_masks(shape: tuple[int, int], cx: int, cy: int, d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from contour._native.backend import via_annulus_masks

    return via_annulus_masks(shape, int(cx), int(cy), float(d))


def _mean_mask(patch: np.ndarray, m: np.ndarray) -> float:
    from contour._native.backend import via_mask_mean

    return via_mask_mean(patch, m)


def _center_in_brightness_range(center_grey: float, hyp: str, config: HeuristicViaDetectorConfig) -> bool:
    from contour._native.backend import via_center_in_range

    return via_center_in_range(center_grey, hyp, config)


def _contrast_for_polarity(
    gray: np.ndarray, cmask: np.ndarray, imask: np.ndarray, omask: np.ndarray, hyp: str
) -> float:
    from contour._native.backend import via_polarity_contrast

    return via_polarity_contrast((_mean_mask(gray, cmask), _mean_mask(gray, imask), _mean_mask(gray, omask)), hyp)


def _local_center_background_contrast(gray: np.ndarray, cx: int, cy: int, d: float, hyp: str) -> float:
    from contour._native.backend import via_polarity_contrast

    core, background = _local_background_masks(gray.shape[:2], int(cx), int(cy), float(d))
    if hyp not in ("bright", "dark"):
        return 0.0
    return via_polarity_contrast((_mean_mask(gray, core), 0.0, _mean_mask(gray, background)), hyp)


@lru_cache(maxsize=2048)
def _local_background_masks(shape: tuple[int, int], cx: int, cy: int, d: float) -> tuple[np.ndarray, np.ndarray]:
    from contour._native.backend import via_background_masks

    return via_background_masks(shape, int(cx), int(cy), float(d))


def _local_structure_metrics(
    gradient_x: np.ndarray,
    gradient_y: np.ndarray,
    gradient_magnitude: np.ndarray,
    cx: float,
    cy: float,
    d: float,
    contrast: float,
) -> tuple[float, float, float]:
    """Return line coherence, closed-edge SNR and normalized edge sharpness."""
    from contour._native.backend import via_local_structure

    return via_local_structure(
        (gradient_x, gradient_y, gradient_magnitude), (float(cx), float(cy)), float(d), float(contrast)
    )


def _candidate_bbox(
    center_x: float,
    center_y: float,
    diameter: float,
) -> tuple[int, int, int, int]:
    from contour._native.backend import via_candidate_bbox

    return via_candidate_bbox(center_x, center_y, diameter)
