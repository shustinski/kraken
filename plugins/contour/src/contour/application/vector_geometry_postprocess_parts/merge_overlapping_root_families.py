"""vector_geometry_postprocess: merge overlapping root families."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def merge_overlapping_root_families_near_polygons(
    polygons: list[PolygonData],
    polygon_ids: set[int] | int,
    *,
    expand_touching_roots: bool = True,
) -> list[PolygonData]:
    return _native.pp_merge_near(polygons, polygon_ids, expand_touching_roots)


def merge_overlapping_root_families(
    polygons: list[PolygonData],
    *,
    candidate_roots: set[int] | None = None,
) -> list[PolygonData]:
    return _native.pp_merge(polygons, candidate_roots)
