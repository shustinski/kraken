"""vector_geometry_postprocess: repair invalid polygon descriptions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def summarize_invalid_polygon_description_reasons(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings | None = None,
) -> list[tuple[str, int]]:
    return _native.pp_summary(polygons, settings)


def repair_invalid_polygon_descriptions(
    polygons: list[PolygonData],
    settings: VectorGeometrySettings | None = None,
) -> list[PolygonData]:
    return _native.pp_repair_descriptions(polygons, settings)


def _polygon_topo_points_key(points: list[tuple[float, float]]) -> object:
    return _native.pp_points_key(points)


def _single_polygon_topo_signature(polygon: PolygonData) -> tuple[object, ...]:
    return _native.pp_signature(polygon)


def _polygons_topo_signature(polygons: list[PolygonData]) -> tuple[tuple[object, ...], ...]:
    return _native.pp_signatures(polygons)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
