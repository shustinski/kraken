"""detector: filter holes by source."""

from __future__ import annotations

import cv2
import numpy as np

from contour._native import backend
from contour.domain import PolygonData
from contour.utils import ensure_uint8


def _filter_holes_by_source_contrast(
    polygons: list[PolygonData],
    source_image: np.ndarray | None,
    *,
    min_source_contrast: float,
    min_source_contrast_fraction: float,
) -> list[PolygonData]:
    if source_image is None or not any(polygon.is_hole for polygon in polygons):
        return polygons
    if source_image.ndim == 3:
        source_gray = cv2.cvtColor(ensure_uint8(source_image), cv2.COLOR_BGR2GRAY)
    else:
        source_gray = ensure_uint8(source_image)
    if source_gray.size == 0:
        return polygons

    return backend.contrast_holes(polygons, source_gray, min_source_contrast, min_source_contrast_fraction)
