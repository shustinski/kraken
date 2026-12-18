"""structural_watershed: wide interior markers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


def _wide_interior_markers(
    features: _StructuralFeatures,
    existing_core_seeds: np.ndarray,
    config: StructuralWatershedConfig,
) -> np.ndarray:
    """Confident interiors of wide conductors, including dark rim-bounded fills."""
    from contour._native.backend import structural_wide_markers

    return structural_wide_markers(features, existing_core_seeds, config)


def _eroded_wide_cores(core_seeds: np.ndarray, radius: float) -> np.ndarray:
    from contour._native.backend import structural_wide_cores

    return structural_wide_cores(core_seeds, radius)


def _rim_walls(features: _StructuralFeatures) -> np.ndarray:
    from contour._native.backend import structural_rim_walls

    return structural_rim_walls(features)


def _label_rim_contact(labels: np.ndarray, count: int, rim_walls: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_rim_contact

    return structural_rim_contact(labels, count, rim_walls)


def _label_mean(labels: np.ndarray, count: int, values: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_label_mean

    return structural_label_mean(labels, count, values)


def _erode_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    from contour._native.backend import structural_erode

    return structural_erode(mask, radius)


def _combine_foreground_markers(ridge_markers: np.ndarray, wide_markers: np.ndarray) -> np.ndarray:
    """Keep simple wide interiors; replace merged interiors with their ridges.

    A wide core that already covers several parallel traces would recreate the
    merge failure. Those cores are dropped and the interior ridge centerlines
    become the instance markers. Ridges that only touch a kept plate are rims
    and are discarded so they cannot split it.
    """
    from contour._native.backend import structural_combine_foreground

    return structural_combine_foreground(ridge_markers, wide_markers)


def _fill_small_holes(mask: np.ndarray, *, max_area: int) -> np.ndarray:
    from contour._native.backend import structural_fill_holes

    return structural_fill_holes(mask, max_area)


def _background_markers(
    features: _StructuralFeatures,
    groove_seeds: np.ndarray,
    ridge_markers: np.ndarray,
    foreground_markers: np.ndarray,
    config: StructuralWatershedConfig,
) -> np.ndarray:
    """Background only in high-confidence separators, never inside traces.

    Existing groove seeds are built for a binary core/groove watershed and are
    too dense for instance markers: they occupy conductor interiors and turn
    merges into misses. Inter-ridge valleys handle narrow gaps; distant dark
    substrate handles open fields.
    """
    from contour._native.backend import structural_background

    return structural_background(features, ridge_markers, foreground_markers, config)


def _confident_substrate(features: _StructuralFeatures, foreground_markers: np.ndarray) -> np.ndarray:
    """High-confidence substrate: dark, calm, and far from foreground markers."""
    from contour._native.backend import structural_substrate

    return structural_substrate(features, foreground_markers)


def _inter_ridge_valleys(
    features: _StructuralFeatures,
    ridge_markers: np.ndarray,
    config: StructuralWatershedConfig,
) -> np.ndarray:
    from contour._native.backend import structural_valleys

    return structural_valleys(features, ridge_markers, config)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.structural_watershed_parts.clamped_structural_watershed_config import (
        StructuralWatershedConfig,
    )
    from contour.vision.metal_recovery.structural_watershed_parts.extract_structural_features import _StructuralFeatures
