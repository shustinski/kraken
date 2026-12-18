"""Qt/domain adapter for the native incremental polygon grid."""

from __future__ import annotations

from contour._native.backend import PolygonSpatialIndex
from contour.domain import PolygonData
from contour.graphics.editor_scene_parts.module_state import _POLYGON_SPATIAL_CELL_SIZE


class _PolygonSpatialIndex:
    def __init__(self, cell_size: float = _POLYGON_SPATIAL_CELL_SIZE) -> None:
        self._native = PolygonSpatialIndex(float(cell_size))

    def clear(self) -> None:
        self._native.clear()

    def upsert(self, polygon: PolygonData) -> None:
        self._native.upsert(polygon.id, polygon.bbox)

    def remove(self, polygon_id: int) -> None:
        self._native.remove(polygon_id)

    def query_bbox(self, bbox: tuple[int, int, int, int], *, padding: float = 0.0) -> set[int]:
        return self._native.query_bbox(bbox, float(padding))

    def query_point(self, x_coord: float, y_coord: float, *, padding: float = 0.0) -> set[int]:
        return self._native.query_point(float(x_coord), float(y_coord), float(padding))
