"""vector_geometry_postprocess: collapse redundant vertices polygon."""

from __future__ import annotations

from dataclasses import dataclass

from contour._native import backend as _native
from contour.domain import PolygonData


def _ring_ok_after_spike_removal(points: list[tuple[float, float]]) -> bool:
    return _native.pp_ring_ok(points)


def _polygon_contains_point(poly: PolygonData, point: tuple[float, float]) -> bool:
    return _native.pp_contains(poly, point)


def _mask_helpers():
    from contour.application.vector_geometry_postprocess_parts import module_state

    if module_state._MASK_HELPERS is None:
        from ...graphics.geometry import (
            _bbox_from_points,
            _polygons_from_mask,
            _render_polygon_collection_on_mask,
            _union_bbox,
        )

        module_state._MASK_HELPERS = (
            _bbox_from_points,
            _polygons_from_mask,
            _render_polygon_collection_on_mask,
            _union_bbox,
        )
    return module_state._MASK_HELPERS


def _bboxes_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return _native.vector_overlap(a, b)


@dataclass(slots=True)
class VectorGeometrySettings:
    """Editor / frame-sync vector cleanup (independent of mask extraction settings)."""

    clip_to_frame_on_sync: bool = True
    #: Minimum oriented area (px²) for an outer ring; excludes vias (`category=="via"` or `shape_hint=="box"`).
    min_outer_area_px2: float = 60_000.0
    #: Holes smaller than this area are filled; ``0`` disables.
    min_hole_area_to_remove_px2: float = 100_000.0
    #: Merge conductors whose filled regions intersect after edits (vertex / polygon moves).
    merge_overlapping_on_edit: bool = True
    #: Local edits touching at least this many polygons may defer overlap merge after commit.
    #: Topology repair (self-intersection dissolve) always runs synchronously.
    deferred_geometry_repair_affected_threshold: int = 48
    #: Interior angle threshold in degrees; spikes with a smaller apex angle at a vertex are removed. ``0`` disables.
    min_spike_interior_angle_deg: float = 30.0
    #: Drop unparented 3-vertex **outer** polygons (non-via) as triangle artifacts — disable if intentional triangles occur.
    drop_three_vertex_triangle_artifacts: bool = True


def _point_finite(p: tuple[float, float]) -> bool:
    return _native.pp_finite(p)


def _refresh_metrics(poly: PolygonData) -> None:
    return _native.pp_refresh(poly)


def _ring_has_usable_geometry(points: list[tuple[float, float]]) -> bool:
    return _native.pp_usable(points)


def collapse_redundant_vertices_in_polygons(polygons: list[PolygonData]) -> list[PolygonData]:
    return _native.pp_collapse_all(polygons)


def collapse_redundant_vertices_for_polygon_ids(
    polygons: list[PolygonData],
    polygon_ids: set[int],
) -> tuple[list[PolygonData], set[int]]:
    return _native.pp_collapse_scoped(polygons, polygon_ids)


def _replace_polygon_in_list(polygons: list[PolygonData], replacement: PolygonData) -> list[PolygonData]:
    return _native.pp_replace(polygons, replacement)


def drop_polygons_invalid_points(polygons: list[PolygonData]) -> list[PolygonData]:
    return _native.pp_drop_invalid(polygons)


def filter_simple_valid_polygons(polygons: list[PolygonData]) -> list[PolygonData]:
    # Keep mask-extracted rings even when :func:`is_valid_closed_polygon_ring` rejects them,
    # otherwise hierarchy (outer + holes) silently collapses during editor post-process.
    return _native.pp_filter_usable(polygons)


def _is_small_inner_area(poly: PolygonData, min_area_px2: float) -> bool:
    return _native.pp_small_area(poly, min_area_px2)


def dissolve_small_holes(polygons: list[PolygonData], min_area_px2: float) -> list[PolygonData]:
    return _native.pp_dissolve_holes(polygons, min_area_px2)


def dissolve_small_holes_scoped(
    polygons: list[PolygonData],
    min_area_px2: float,
    affected_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_dissolve_holes_scoped(polygons, min_area_px2, affected_ids)


def drop_orphan_holes(polygons: list[PolygonData]) -> list[PolygonData]:
    return _native.pp_drop_orphans(polygons)


def _is_via_like(polygon: PolygonData) -> bool:
    return _native.pp_via(polygon)


def reparent_polygons_orphaned_by_ids(
    polygons: list[PolygonData],
    removed_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_reparent(polygons, removed_ids)


def _root_id_for_polygon(polygons_by_id: dict[int, PolygonData], polygon_id: int) -> int | None:
    return _native.pp_root(polygons_by_id, polygon_id)
