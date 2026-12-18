"""serializers: select vertex slit hole."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend
from contour._native.backend import CifBoundaryIndex as _BoundaryEdgeIndex
from contour.domain import PolygonData
from contour.serializers_parts.boundary_vertices_by_distance import (
    _dedupe_closed_points,
)
from contour.serializers_parts.module_state import _BOUNDARY_SNAP_NEIGHBOR_WINDOW

_CACHED_BOUNDARY_GEOMETRY: object | None = None
_CACHED_BOUNDARY_INDEX: _BoundaryEdgeIndex | None = None


def _boundary_edge_index(geometry: object) -> _BoundaryEdgeIndex:
    global _CACHED_BOUNDARY_GEOMETRY, _CACHED_BOUNDARY_INDEX
    if _CACHED_BOUNDARY_GEOMETRY is geometry and _CACHED_BOUNDARY_INDEX is not None:
        return _CACHED_BOUNDARY_INDEX
    index = _BoundaryEdgeIndex(geometry)
    _CACHED_BOUNDARY_GEOMETRY = geometry
    _CACHED_BOUNDARY_INDEX = index
    return index


def _segments_properly_cross(
    start: tuple[float, float],
    end: tuple[float, float],
    edge: tuple[float, float, float, float],
) -> bool:
    return backend.cif_crosses(start, end, [edge])


def _select_vertex_slit_for_hole(
    hole_points: list[tuple[float, float]],
    parent_solid,
    *,
    outer: list[tuple[float, float]],
    linked_hole_rings: list[tuple[int, list[tuple[float, float]]]] | None = None,
) -> tuple[int, tuple[float, float], int, int, list[tuple[float, float]]] | None:
    from shapely.geometry import LineString

    return backend.cif_select_slit(
        hole_points,
        [(-1, outer), *(linked_hole_rings or [])],
        parent_solid,
        _boundary_edge_index(parent_solid),
        LineString,
        _BOUNDARY_SNAP_NEIGHBOR_WINDOW,
    )


def _trace_linked_hole_cycle(
    path: list[tuple[float, float]],
    hole_points: list[tuple[float, float]],
    *,
    hole_index: int,
    start_vertex_index: int,
    detours_by_ring: dict[int, dict[int, list[_HoleLinkDetour]]],
    encoded_holes: list[tuple[PolygonData, list[tuple[float, float]]]],
) -> None:
    path[:] = backend.cif_trace_cycle(
        path,
        hole_points,
        hole_index,
        start_vertex_index,
        detours_by_ring,
        [points for _polygon, points in encoded_holes],
    )


def _rotate_open_ring(points: list[tuple[float, float]], start_index: int) -> list[tuple[float, float]]:
    return points[start_index:] + points[:start_index]


def _signed_ring_area(points: list[tuple[float, float]]) -> float:
    return backend.cif_signed_area(points)


def _ring_with_orientation(
    points: list[tuple[float, float]],
    *,
    positive_area: bool,
) -> list[tuple[float, float]]:
    ring = _dedupe_closed_points(points)
    if len(ring) < 3:
        return ring
    if (_signed_ring_area(ring) > 0.0) != positive_area:
        ring.reverse()
    return ring


def _edge_parameter(
    start: tuple[float, float],
    end: tuple[float, float],
    point: tuple[float, float],
) -> float:
    return backend.cif_edge_parameter(start, end, point)


if TYPE_CHECKING:
    from contour.serializers_parts.module_state import _HoleLinkDetour
