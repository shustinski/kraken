"""detector: rasterize accepted conductors."""

from __future__ import annotations

import numpy as np

from contour._native import backend
from contour.domain import PolygonData


def _rasterize_accepted_conductors(
    polygons: list[PolygonData],
    shape: tuple[int, int],
) -> np.ndarray:
    """Build a filled mask while preserving holes and nested conductors."""
    return backend.metal_raster(polygons, shape)
