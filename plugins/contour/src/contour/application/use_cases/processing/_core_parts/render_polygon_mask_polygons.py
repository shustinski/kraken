"""_core: render polygon mask polygons."""

from __future__ import annotations

from typing import Any

import numpy as np

from contour._native import backend
from contour.domain import PolygonData


def _render_polygon_mask_from_polygons(source: Any, polygons: list[PolygonData]) -> np.ndarray:
    shape = np.asarray(source).shape[:2]
    return backend.polygon_fill(shape, polygons)
