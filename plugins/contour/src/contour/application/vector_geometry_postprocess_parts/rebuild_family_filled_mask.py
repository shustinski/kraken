"""vector_geometry_postprocess: rebuild family filled mask."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def _rebuild_family_from_filled_mask(family: list[PolygonData]) -> list[PolygonData]:
    return _native.pp_rebuild(family)


def _polygon_ring_needs_dissolve(polygon: PolygonData) -> bool:
    return _native.pp_invalid(polygon)


def _polygon_ring_has_keyhole_bridge(polygon: PolygonData) -> bool:
    return _native.pp_keyhole(polygon)


def _polygon_ring_needs_explicit_topology_repair(polygon: PolygonData) -> bool:
    return _native.pp_explicit(polygon)
