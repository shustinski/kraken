"""vector_geometry_postprocess: merge candidate roots after."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def _promoted_root_ids_before_reparent(polygons: list[PolygonData], removed_ids: set[int]) -> set[int]:
    return _native.pp_promoted(polygons, removed_ids)


def _expand_roots_by_touching_bboxes(
    seed_roots: set[int],
    root_bboxes: dict[int, tuple[int, int, int, int]],
) -> set[int]:
    return _native.pp_expand(seed_roots, root_bboxes)


def _merge_candidate_roots_after_removal(
    polygons: list[PolygonData],
    removed_ids: set[int],
    *,
    removed_polygons: list[PolygonData] | None = None,
) -> set[int] | None:
    return _native.pp_candidates_removed(polygons, removed_ids, removed_polygons)


def union_after_removing_polygon_ids(
    remaining: list[PolygonData],
    removed_ids: set[int],
    *,
    removed_polygons: list[PolygonData] | None = None,
) -> list[PolygonData]:
    return _native.pp_union_removed(remaining, removed_ids, removed_polygons)


def apply_orphan_cleanup_after_removal(
    remaining: list[PolygonData],
    removed_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_cleanup_removed(remaining, removed_ids)


def apply_topology_repair_after_edit(
    polygons: list[PolygonData],
    *,
    changed_polygon_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_topology_edit(polygons, changed_polygon_ids)


def apply_overlap_merge_after_edit(
    polygons: list[PolygonData],
    *,
    removed_ids: set[int],
    removed_polygons: list[PolygonData] | None = None,
    changed_polygon_ids: set[int] | None = None,
) -> list[PolygonData]:
    return _native.pp_merge_edit(polygons, removed_ids, removed_polygons, changed_polygon_ids)


def _repair_still_invalid_ring_families(
    polygons: list[PolygonData],
    *,
    seed_polygon_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_repair_still_invalid(polygons, seed_polygon_ids)


def apply_delete_area_geometry_repair(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings,
    *,
    changed_polygon_ids: set[int],
    removed_ids: set[int],
    removed_polygons: list[PolygonData] | None = None,
) -> list[PolygonData]:
    return _native.pp_delete_repair(polygons, settings, changed_polygon_ids, removed_ids, removed_polygons)


def apply_heavy_geometry_repair_after_edit(
    polygons: list[PolygonData],
    *,
    changed_polygon_ids: set[int],
    removed_ids: set[int],
    removed_polygons: list[PolygonData] | None = None,
) -> list[PolygonData]:
    return _native.pp_heavy_repair(polygons, changed_polygon_ids, removed_ids, removed_polygons)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
