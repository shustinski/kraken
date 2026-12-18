"""serializers: connected cif families."""

from __future__ import annotations

from contour.domain import PolygonData


def _connected_cif_families(
    outer: PolygonData,
    holes: list[PolygonData],
) -> list[tuple[PolygonData, list[PolygonData]]]:
    from contour._native import backend

    return backend.cif_connected(outer, holes)
