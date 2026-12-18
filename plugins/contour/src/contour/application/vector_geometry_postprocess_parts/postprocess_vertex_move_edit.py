"""vector_geometry_postprocess: postprocess vertex move edit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def postprocess_vertex_move_edit(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings,
    *,
    polygon_id: int,
    vertex_index: int,
    new_point: tuple[float, float],
) -> tuple[list[PolygonData], bool, int | None]:
    return _native.pp_vertex_edit(polygons, settings, polygon_id, vertex_index, new_point)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
