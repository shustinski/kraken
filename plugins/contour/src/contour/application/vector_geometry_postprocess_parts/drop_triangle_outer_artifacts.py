"""vector_geometry_postprocess: drop triangle outer artifacts."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def drop_triangle_outer_artifacts(
    polygons: list[PolygonData],
    enabled: bool,
    *,
    min_outer_area_px2: float = 0.0,
) -> list[PolygonData]:
    return _native.pp_drop_triangles(polygons, enabled, min_outer_area_px2, None)


def drop_triangle_outer_artifacts_scoped(
    polygons: list[PolygonData],
    affected_ids: set[int],
    enabled: bool,
    *,
    min_outer_area_px2: float = 0.0,
) -> list[PolygonData]:
    return _native.pp_drop_triangles(polygons, enabled, min_outer_area_px2, affected_ids)
