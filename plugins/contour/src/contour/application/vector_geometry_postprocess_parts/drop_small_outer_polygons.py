"""vector_geometry_postprocess: drop small outer polygons."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def should_defer_overlap_merge_after_edit(
    settings: VectorGeometrySettings,
    *,
    changed_polygon_ids: set[int],
    removed_ids: set[int],
) -> bool:
    return _native.pp_defer(settings, changed_polygon_ids, removed_ids)


def should_defer_geometry_repair(
    settings: VectorGeometrySettings,
    *,
    changed_polygon_ids: set[int],
    removed_ids: set[int],
) -> bool:
    """Backward-compatible alias for overlap-merge deferral."""

    return should_defer_overlap_merge_after_edit(
        settings,
        changed_polygon_ids=changed_polygon_ids,
        removed_ids=removed_ids,
    )


def drop_small_outer_polygons(polygons: list[PolygonData], min_area_px2: float) -> list[PolygonData]:
    return _native.pp_drop_small(polygons, min_area_px2, None)


def drop_small_outer_polygons_scoped(
    polygons: list[PolygonData],
    min_area_px2: float,
    affected_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_drop_small(polygons, min_area_px2, affected_ids)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
