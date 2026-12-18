"""vector_geometry_postprocess: overlapping root family ids."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def _dissolve_family_to_simple_rings(family: list[PolygonData]) -> list[PolygonData]:
    return _native.pp_dissolve_family(family)


def _make_valid_union_of_family_rings(family: list[PolygonData]):
    return _native.pp_valid_union(family)


def polygon_description_is_invalid(polygon: PolygonData) -> bool:
    return _native.pp_invalid(polygon)


def polygon_description_invalid_reason(polygon: PolygonData) -> str | None:
    return _native.pp_reason(polygon)


def overlapping_root_family_ids(polygons: list[PolygonData]) -> set[int]:
    return _native.pp_overlapping(polygons)


def overlapping_root_family_ids_near_roots(
    polygons: list[PolygonData],
    candidate_roots: set[int],
) -> set[int]:
    return _native.pp_overlapping_near(polygons, candidate_roots)


def overlap_check_roots_for_layer_patch(
    polygons: list[PolygonData],
    removed_polygons: list[PolygonData],
    added_or_changed: list[PolygonData],
) -> set[int]:
    return _native.pp_overlap_roots(polygons, removed_polygons, added_or_changed)


def apply_overlap_repair_patch(
    existing: dict[int, list[str]],
    polygons: list[PolygonData],
    overlap_check_roots: set[int],
) -> dict[int, list[str]]:
    return _native.pp_overlap_patch(existing, polygons, overlap_check_roots)
