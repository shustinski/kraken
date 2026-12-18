"""vector_geometry_postprocess: postprocess after layer patch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def postprocess_after_editor_mutation(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings,
    *,
    frame_width_height: tuple[int, int] | None = None,
    include_merge: bool,
) -> tuple[list[PolygonData], bool]:
    return _native.pp_editor(polygons, settings, frame_width_height, include_merge)


def postprocess_after_layer_patch(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings,
    *,
    changed_polygon_ids: set[int],
    frame_width_height: tuple[int, int] | None = None,
    include_merge: bool = False,
) -> tuple[list[PolygonData], bool]:
    return _native.pp_layer_patch(polygons, settings, changed_polygon_ids, frame_width_height, include_merge)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
