"""vector_geometry_postprocess: apply vertex position scoped."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def apply_vertex_position_to_clone(
    polygons: list[PolygonData],
    polygon_id: int,
    vertex_index: int,
    new_point: tuple[float, float],
) -> list[PolygonData]:
    return _native.pp_vertex_clone(polygons, polygon_id, vertex_index, new_point)


def apply_vertex_position_scoped(
    polygons: list[PolygonData],
    polygon_id: int,
    vertex_index: int,
    new_point: tuple[float, float],
) -> tuple[list[PolygonData], bool]:
    return _native.pp_vertex_scoped(polygons, polygon_id, vertex_index, new_point)


def apply_vertex_delete_to_clone(
    polygons: list[PolygonData],
    polygon_id: int,
    vertex_index: int,
) -> list[PolygonData]:
    return _native.pp_vertex_delete(polygons, polygon_id, vertex_index)
