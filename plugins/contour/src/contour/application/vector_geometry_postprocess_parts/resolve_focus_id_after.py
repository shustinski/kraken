"""vector_geometry_postprocess: resolve focus id after."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def apply_polygon_points_to_clone(
    polygons: list[PolygonData],
    polygon_id: int,
    new_points: list[tuple[float, float]],
) -> list[PolygonData]:
    return _native.pp_points_clone(polygons, polygon_id, new_points)


def resolve_focus_id_after_geometry_pass(
    before_polygons: list[PolygonData],
    polygon_id_hint: int,
    after_polygons: list[PolygonData],
) -> int | None:
    return _native.pp_focus(before_polygons, polygon_id_hint, after_polygons)
