"""serializers: punch nested outer covers."""

from __future__ import annotations

from contour.domain import PolygonData


def _punch_nested_outer_covers(polygons: list[PolygonData]) -> list[PolygonData]:
    from contour._native import backend

    return backend.cif_punch(polygons)
