"""serializers: boundary vertices by distance."""

from __future__ import annotations

import numpy as np

from contour._native import backend
from contour.domain import PolygonData
from contour.serializers_parts.module_state import _BOUNDARY_SNAP_NEIGHBOR_WINDOW


def _polygon_to_cif_line(polygon: PolygonData, image_width: int, image_height: int) -> str:
    return backend.cif_line(polygon.points, polygon.shape_hint == "box", image_width, image_height)


def _to_local_int_points(points: list[tuple[float, float]], left: int, top: int) -> np.ndarray:
    return backend.local_vertices(points, left, top)


def _dedupe_closed_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return backend.clean_ring(points)


def _ring_has_retracing_entry_edge(ring: list[tuple[float, float]]) -> bool:
    """True when closing the ring immediately retraces its first edge.

    Legacy CIF keyholes sometimes repeat the bridge vertex, so a zero-length
    ``A -> A`` pair is treated as the hole mouth and the real bridge is swallowed
    into the hole outline as a long spike.
    """

    return backend.cif_retraces(ring)


def _is_simple_extracted_hole_ring(ring: list[tuple[float, float]]) -> bool:
    """Reject nested keyholes that still contain their own bridge vertices."""

    return backend.cif_simple_hole(ring)


def _has_duplicate_points(points: list[tuple[float, float]]) -> bool:
    return backend.repeated_coordinate(points)


def _rightmost_point_index(points: list[tuple[float, float]]) -> int:
    return backend.cif_rightmost(points)


def _point_distance_squared(
    left: tuple[float, float],
    right: tuple[float, float],
) -> float:
    return backend.cif_distance_squared(left, right)


def _boundary_vertices_by_distance(
    boundary: list[tuple[float, float]],
    hole_start: tuple[float, float],
    *,
    neighbor_window: int = _BOUNDARY_SNAP_NEIGHBOR_WINDOW,
    prefer_same_x_side: bool = True,
) -> list[tuple[tuple[float, float], int]]:
    indices = backend.cif_boundary_order(boundary, hole_start, neighbor_window, prefer_same_x_side)
    return [(boundary[index], index) for index in indices]


def _snap_hole_to_boundary_vertex(
    boundary: list[tuple[float, float]],
    hole_start: tuple[float, float],
    *,
    neighbor_window: int = _BOUNDARY_SNAP_NEIGHBOR_WINDOW,
) -> tuple[tuple[float, float], int] | None:
    """Return the nearest boundary vertex candidate (without material coverage check)."""

    ranked = _boundary_vertices_by_distance(
        boundary,
        hole_start,
        neighbor_window=neighbor_window,
    )
    if not ranked:
        return None
    outer_anchor, boundary_index = ranked[0]
    return outer_anchor, boundary_index
