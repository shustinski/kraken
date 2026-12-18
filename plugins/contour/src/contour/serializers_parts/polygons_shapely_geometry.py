"""serializers: polygons shapely geometry."""

from __future__ import annotations

from contour.domain import PolygonData


def _polygons_from_shapely_geometry(geometry, *, start_id: int) -> list[PolygonData]:
    from contour._native import backend

    return backend.cif_polygons_from_geometry(geometry, start_id)
