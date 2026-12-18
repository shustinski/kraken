from __future__ import annotations

from contour._native.backend import buffer_ring, offset_conductors

from .polygon import PolygonData


def offset_conductor_polygons(polygons: list[PolygonData], offset_px: float) -> list[PolygonData]:
    """Expand or shrink conductors with the existing GEOS buffer algorithm."""
    return offset_conductors(polygons, float(offset_px))


def _buffer_ring(points: list[tuple[float, float]], distance: float) -> list[tuple[float, float]] | None:
    return buffer_ring(points, distance)
