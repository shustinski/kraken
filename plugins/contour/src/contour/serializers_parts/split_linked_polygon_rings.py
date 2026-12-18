"""serializers: split linked polygon rings."""

from __future__ import annotations

from contour.domain import compute_polygon_metrics
from contour.serializers_parts.cif_paint_mask_ring import (
    _collapse_recovered_outline,
)


def _split_linked_polygon_rings(
    points: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]:
    from contour._native import backend

    return backend.cif_split_rings(points, compute_polygon_metrics, _collapse_recovered_outline)
