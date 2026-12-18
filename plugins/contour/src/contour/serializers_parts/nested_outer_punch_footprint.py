"""serializers: nested outer punch footprint."""

from __future__ import annotations

from contour.domain import PolygonData


def _family_geometry(outer: PolygonData, holes: list[PolygonData]):
    from contour._native import backend

    return backend.cif_family_geometry(outer, holes)


def _nested_outer_punch_footprint(small_solid, large_geom):
    from contour._native import backend

    return backend.cif_footprint(small_solid, large_geom)
