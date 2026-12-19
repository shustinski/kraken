"""CIF keyhole encoding boundary; topology and path traversal run in Rust."""

from __future__ import annotations

from contour._native import backend
from contour.domain import PolygonData
from contour.serializers_parts.cv_object_polygon import _note_cif_phase_timing, _note_cif_slit_target
from contour.serializers_parts.module_state import _BOUNDARY_SNAP_NEIGHBOR_WINDOW


def _encode_parent_with_holes_link_path(parent: PolygonData, holes: list[PolygonData]) -> list[tuple[float, float]]:
    return backend.cif_encode_holes(
        parent.points,
        parent.id,
        [(hole.id, hole.points) for hole in holes],
        _BOUNDARY_SNAP_NEIGHBOR_WINDOW,
        _note_cif_phase_timing,
        _note_cif_slit_target,
    )
