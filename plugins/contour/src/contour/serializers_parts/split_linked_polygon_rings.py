"""serializers: split linked polygon rings."""

from __future__ import annotations


def _split_linked_polygon_rings(
    points: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]:
    from contour._native import backend

    return backend.cif_split_rings(points)
