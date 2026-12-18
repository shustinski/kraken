"""vector_geometry_postprocess: repair family by keyhole."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def _repair_family_by_keyhole_split(family: list[PolygonData]) -> list[PolygonData] | None:
    return _native.pp_split_keyhole(family)
