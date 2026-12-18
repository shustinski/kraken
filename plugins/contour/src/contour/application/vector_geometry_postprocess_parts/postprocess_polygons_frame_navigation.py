"""vector_geometry_postprocess: postprocess polygons frame navigation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def postprocess_polygons_for_frame_navigation(
    polygons: list[PolygonData],
    frame_width: int,
    frame_height: int,
    settings: VectorGeometrySettings,
) -> tuple[list[PolygonData], bool]:
    return _native.pp_navigation(polygons, frame_width, frame_height, settings)


def _invalidate_authored_cif_paint_for_edit(
    polygons: list[PolygonData],
    target: PolygonData,
) -> None:
    return _native.pp_invalidate(polygons, target)


def apply_edge_translation_to_clone(
    polygons: list[PolygonData],
    polygon_id: int,
    edge_index: int,
    delta: tuple[float, float],
) -> list[PolygonData]:
    return _native.pp_edge_clone(polygons, polygon_id, edge_index, delta)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
