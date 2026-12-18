"""structural_watershed: ridge markers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


def _ridge_markers(
    features: _StructuralFeatures,
    config: StructuralWatershedConfig,
) -> tuple[np.ndarray, np.ndarray]:
    from contour._native.backend import structural_ridge_markers

    return structural_ridge_markers(features, config)


def _paired_rim_center_response(features: _StructuralFeatures) -> np.ndarray:
    """Scale-selected midline between a pair of bright rims with a bright fill."""
    from contour._native.backend import structural_ribbon

    return structural_ribbon(features)


def _remap_offset(
    values: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
) -> np.ndarray:
    from contour._native.backend import structural_remap_offset

    return structural_remap_offset(values, grid_x, grid_y, dx, dy)


def _non_maximum_suppress(response: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    """Keep local maxima of ridge response in the direction across the ridge."""
    from contour._native.backend import structural_ridge_nms

    return structural_ridge_nms(response, orientation)


def _shift_no_wrap(values: np.ndarray, dx: int, dy: int) -> np.ndarray:
    from contour._native.backend import structural_shift

    return structural_shift(values, dx, dy)


def _link_along_orientation(
    binary: np.ndarray,
    orientation: np.ndarray,
    *,
    length_px: int,
    block: np.ndarray | None = None,
) -> np.ndarray:
    """Close only short longitudinal gaps; never across a transverse boundary."""
    from contour._native.backend import structural_link_orientation

    return structural_link_orientation(binary, orientation, length_px, block)


def _oriented_line_kernel(size: int, angle: float) -> np.ndarray:
    from contour._native.backend import structural_line_kernel

    return structural_line_kernel(size, angle)


def _filter_short_components(mask: np.ndarray, *, min_area: int, min_length: int) -> np.ndarray:
    from contour._native.backend import structural_filter_components

    return structural_filter_components(mask, min_area, min_length)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.structural_watershed_parts.clamped_structural_watershed_config import (
        StructuralWatershedConfig,
    )
    from contour.vision.metal_recovery.structural_watershed_parts.extract_structural_features import _StructuralFeatures
