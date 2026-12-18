"""serializers: recover cut hole topology."""

from __future__ import annotations

from contour.domain import PolygonData
from contour.serializers_parts.cif_paint_mask_ring import (
    _legacy_cut_hole_recovery_enabled,
    _nested_outer_punch_on_load_enabled,
)


def _recover_cut_hole_topology(
    polygons: list[PolygonData],
    image_size: tuple[int, int] | None,
    *,
    cutout_display: bool = False,
) -> list[PolygonData]:
    from contour._native import backend

    return backend.cif_recover(
        polygons,
        image_size,
        cutout_display,
        _legacy_cut_hole_recovery_enabled(),
        _nested_outer_punch_on_load_enabled(),
    )
