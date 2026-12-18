"""vector_geometry_postprocess: postprocess after vertex move."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def postprocess_after_vertex_move(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings,
    *,
    polygon_id: int | None,
) -> tuple[list[PolygonData], bool]:
    return _native.pp_after_vertex(polygons, settings, polygon_id)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
