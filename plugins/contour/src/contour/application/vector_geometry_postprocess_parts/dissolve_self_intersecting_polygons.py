"""vector_geometry_postprocess: dissolve self intersecting polygons."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def dissolve_self_intersecting_polygons(
    polygons: list[PolygonData],
    *,
    include_keyhole_bridges: bool = False,
    changed_polygon_ids: set[int] | None = None,
) -> list[PolygonData]:
    return _native.pp_dissolve(polygons, include_keyhole_bridges, changed_polygon_ids)
