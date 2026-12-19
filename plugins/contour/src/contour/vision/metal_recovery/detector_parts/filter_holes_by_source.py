"""detector: filter holes by source."""

from __future__ import annotations

import numpy as np

from contour._native import backend
from contour.domain import PolygonData


def _filter_holes_by_source_contrast(
    polygons: list[PolygonData],
    source_image: np.ndarray | None,
    *,
    min_source_contrast: float,
    min_source_contrast_fraction: float,
) -> list[PolygonData]:
    if source_image is None or not any(polygon.is_hole for polygon in polygons):
        return polygons
    source_gray = backend.metal_source_gray(source_image)
    if source_gray.size == 0:
        return polygons

    return backend.contrast_holes(polygons, source_gray, min_source_contrast, min_source_contrast_fraction)
