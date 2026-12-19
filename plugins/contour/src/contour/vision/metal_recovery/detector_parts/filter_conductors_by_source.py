"""detector: filter conductors by source."""

from __future__ import annotations

import numpy as np

from contour._native import backend
from contour.domain import PolygonData


def _filter_conductors_by_source_contrast(
    polygons: list[PolygonData],
    source_image: np.ndarray | None,
    *,
    min_contrast: float,
    min_rim_contrast: float | None,
    min_rim_area_fraction: float | None,
) -> list[PolygonData]:
    """Reject dark shadow islands that watershed can grow beside a conductor.

    The rim contrast and area fraction let low-contrast objects through; ``None``
    switches that exemption off.
    """
    if source_image is None or min_contrast <= 0.0 or not polygons:
        return polygons
    source_gray = backend.metal_source_gray(source_image)

    return backend.contrast_conductors(polygons, source_gray, min_contrast, min_rim_contrast, min_rim_area_fraction)
