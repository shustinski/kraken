"""Segmentation for conductors whose fill is as dark as the substrate.

On such frames the metal carries no intensity of its own: the pour interior and
the bare substrate sit at the same grey level, so every seeded algorithm that
starts from bright cores fails.  What remains is the topographic edge, which the
detector renders as a bright ridge on the metal side and a dark trench on the
substrate side.  Those edges close into walls that partition the frame, and the
polarity of the wall tells which of the two neighbouring regions is metal.
"""

from __future__ import annotations

import numpy as np

from ..._native import backend
from ...utils import ensure_uint8
from .gradient_watershed import GradientWatershedConfig


def boundary_relief_field(smoothed: np.ndarray, *, background_sigma: float) -> np.ndarray:
    """Height of every pixel above the local background: ridges positive, trenches negative."""
    return backend.boundary_relief(smoothed, background_sigma)


def seal_edge_walls(ridge: np.ndarray, trench: np.ndarray, *, seal_px: int) -> np.ndarray:
    """Join ridge and trench into continuous walls so that regions stay enclosed."""
    return backend.seal_walls(ridge, trench, seal_px)


def regions_lined_by_ridges(
    wall: np.ndarray,
    ridge: np.ndarray,
    trench: np.ndarray,
    *,
    rim_band_px: int,
    min_region_area: int,
) -> np.ndarray:
    """Keep the regions that a bright ridge lines from the inside.

    An edge is a dipole: its ridge lies on the metal side and its trench on the
    substrate side.  So a region is metal when more of its border touches ridges
    than trenches, which is a discrete count rather than a brightness
    comparison and therefore survives frames where metal and substrate share the
    same grey level.
    """
    return backend.ridge_regions(wall, ridge, trench, rim_band_px, max(1, int(min_region_area)))


def closed_boundary_mask(gray: np.ndarray, config: GradientWatershedConfig) -> np.ndarray:
    """Return the metal mask built from closed edge walls rather than from brightness."""
    source = ensure_uint8(gray)
    if source.ndim != 2 or source.size == 0:
        return np.zeros(source.shape[:2], dtype=np.uint8)

    return backend.closed_boundary(source, config)
