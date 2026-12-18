"""serializers: normalize cif polygon families."""

from __future__ import annotations

from contour.serializers_parts.cif_paint_mask_ring import _ring_coords_from_shapely


def _normalize_cif_polygon_families(
    points: list[tuple[float, float]],
) -> list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] | None:
    from contour._native import backend

    return backend.cif_normalize(points, _ring_coords_from_shapely)
