"""heuristic_detector: local structure metrics."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from contour.vision.via_detection.config import HeuristicViaDetectorConfig, ViaPolarity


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
    return np.indices(shape, dtype=np.float32)


@lru_cache(maxsize=2048)
def _annulus_masks(shape: tuple[int, int], cx: int, cy: int, d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from contour._native.backend import via_annulus_masks

    return via_annulus_masks(shape, int(cx), int(cy), float(d))


def _mean_mask(patch: np.ndarray, m: np.ndarray) -> float:
    mask_u8 = m.view(np.uint8)
    if cv2.countNonZero(mask_u8) == 0:
        return float(np.mean(patch))
    # OpenCV accumulates directly through the mask. NumPy's patch[m] first
    # allocates a temporary array, which is costly in this per-candidate path.
    return float(cv2.mean(patch, mask=mask_u8)[0])


def _center_in_brightness_range(center_grey: float, hyp: str, config: HeuristicViaDetectorConfig) -> bool:
    if hyp in (str(ViaPolarity.BRIGHT), "bright", str(ViaPolarity.RING_DARK_RING), "ring_dark_ring"):
        if not config.bright_range_enabled:
            return True
        return float(config.bright_range_min) <= center_grey <= float(config.bright_range_max)
    if hyp in (str(ViaPolarity.DARK), "dark", str(ViaPolarity.RING_LIGHT_RING), "ring_light_ring"):
        if not config.dark_range_enabled:
            return True
        return float(config.dark_range_min) <= center_grey <= float(config.dark_range_max)
    return True


def _contrast_for_polarity(
    gray: np.ndarray, cmask: np.ndarray, imask: np.ndarray, omask: np.ndarray, hyp: str
) -> float:
    c = _mean_mask(gray, cmask)
    i = _mean_mask(gray, imask)
    o = _mean_mask(gray, omask)
    if hyp in (str(ViaPolarity.BRIGHT), "bright"):
        return c - o
    if hyp in (str(ViaPolarity.DARK), "dark"):
        return o - c
    if hyp in (str(ViaPolarity.RING_LIGHT_RING), "ring_light_ring"):
        return max(0.0, (i - c) + (i - o))
    if hyp in (str(ViaPolarity.RING_DARK_RING), "ring_dark_ring"):
        return max(0.0, (c - i) + (o - i))
    return 0.0


def _local_center_background_contrast(gray: np.ndarray, cx: int, cy: int, d: float, hyp: str) -> float:
    """Contrast of the via core against a true local background annulus."""

    core, background = _local_background_masks(gray.shape[:2], int(cx), int(cy), float(d))
    core_mean = _mean_mask(gray, core)
    background_mean = _mean_mask(gray, background)
    if hyp in (str(ViaPolarity.DARK), "dark"):
        return background_mean - core_mean
    if hyp in (str(ViaPolarity.BRIGHT), "bright"):
        return core_mean - background_mean
    return 0.0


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
        gradient_x, gradient_y, gradient_magnitude, float(cx), float(cy), float(d), float(contrast)
    )


def _candidate_bbox(
    center_x: float,
    center_y: float,
    diameter: float,
) -> tuple[int, int, int, int]:
    """Return a visible global bounding box for accepted and rejected candidates."""

    size = max(1, round(float(diameter)))
    return (
        round(float(center_x) - size * 0.5),
        round(float(center_y) - size * 0.5),
        size,
        size,
    )
