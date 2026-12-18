"""vector_geometry_postprocess: polygons needing repair."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def polygons_needing_repair(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings,
    *,
    include_ring_reasons: bool = True,
    include_overlap: bool = True,
) -> dict[int, list[str]]:
    return _native.pp_needs_repair(polygons, settings, include_ring_reasons, include_overlap)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
