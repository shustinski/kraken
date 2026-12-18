"""detector: polygon interior median."""

from __future__ import annotations

import numpy as np

from contour._native import backend
from contour.domain import PolygonData


def _renumber_polygons_preserving_parents(polygons: list[PolygonData]) -> None:
    backend.stage_renumber(polygons)


def _polygon_interior_median(
    gray: np.ndarray,
    polygon: PolygonData,
    *,
    excluded: list[PolygonData] | None = None,
) -> float | None:
    return backend.interior_median(gray, polygon, excluded or [])
