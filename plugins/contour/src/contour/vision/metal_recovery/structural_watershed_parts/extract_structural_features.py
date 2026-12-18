"""structural_watershed: extract structural features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


@dataclass(frozen=True, slots=True)
class _StructuralFeatures:
    denoised: np.ndarray
    gradient_x: np.ndarray
    gradient_y: np.ndarray
    magnitude: np.ndarray
    structure_orientation: np.ndarray
    coherence: np.ndarray
    ridge_response: np.ndarray
    ridge_orientation: np.ndarray
    ridge_confidence: np.ndarray
    oriented_gradient: np.ndarray
    rim_response: np.ndarray
    persistent_edge: np.ndarray


def _extract_structural_features(
    gray: np.ndarray,
    config: StructuralWatershedConfig,
) -> _StructuralFeatures:
    from contour._native.backend import structural_extract

    return structural_extract(gray, config)


def _structure_tensor_field(
    gradient_x: np.ndarray,
    gradient_y: np.ndarray,
    *,
    smoothing_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (edge orientation in radians, coherence) from the averaged structure tensor."""
    from contour._native.backend import structural_tensor

    return structural_tensor(gradient_x, gradient_y, smoothing_sigma)


def _ridge_scales(config: StructuralWatershedConfig) -> tuple[float, ...]:
    from contour._native.backend import structural_scales

    return tuple(structural_scales(config))


def _multiscale_ridge_evidence(
    denoised: np.ndarray,
    config: StructuralWatershedConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-selected Hessian ridge: response, along-ridge orientation, confidence.

    Each scale is scored independently. The pixel keeps the strongest scale;
    binary detections are never OR-combined.
    """
    from contour._native.backend import structural_ridges

    return structural_ridges(denoised, config)


def _hessian_ridge_at_scale(source: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    from contour._native.backend import structural_hessian

    return structural_hessian(source, sigma)


def _bright_rim_response(denoised: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_rim

    return structural_rim(denoised, magnitude)


def _angles_aligned(first: np.ndarray, second: np.ndarray, *, max_delta: float) -> np.ndarray:
    from contour._native.backend import structural_angles

    return structural_angles(first, second, max_delta)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.structural_watershed_parts.clamped_structural_watershed_config import (
        StructuralWatershedConfig,
    )
