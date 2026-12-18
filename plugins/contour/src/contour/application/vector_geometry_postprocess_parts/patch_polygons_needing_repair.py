"""vector_geometry_postprocess: patch polygons needing repair."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def patch_polygons_needing_repair(
    existing: dict[int, list[str]],
    polygons: list[PolygonData],
    *,
    removed_ids: set[int],
    removed_polygons: list[PolygonData],
    added_or_changed: list[PolygonData],
    settings: VectorGeometrySettings,
    include_overlap: bool = True,
) -> dict[int, list[str]]:
    return _native.pp_patch_repair(
        existing, polygons, removed_ids, removed_polygons, added_or_changed, settings, include_overlap
    )


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
