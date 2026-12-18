"""Topology checks for closed/open polylines (no Qt / OpenCV dependency)."""

from __future__ import annotations

import contour._native.backend as _rust

# --- simple polygon (editor & extraction): no self-intersection, at most one edge per
# vertex position on the ring (no "four edges" meeting in one point from a self-touching ring). ---

# Dense mask-extracted rings can have thousands of vertices; full O(n²) checks are too slow.
TOPOLOGY_CHECK_MAX_VERTICES = 192
# Editor rings with more than a few vertices are checked via GEOS instead of Python segment loops.
_EDITOR_RING_SHAPELY_MIN_VERTICES = 16


def _ring_validity_via_shapely(points: list[tuple[float, float]]) -> bool:
    # Vectorized constructors skip the shapely.geometry.Polygon/LinearRing wrappers, which
    # dominate the cost on rings checked thousands of times per frame.
    return _rust.ring_valid_geos(points)


def closed_ring_has_repeated_vertex(points: list[tuple[float, float]]) -> bool:
    """True when a vertex repeats and is not only the closing duplicate of a ring."""
    return _rust.ring_repeated(points)


def closed_ring_description_is_invalid(points: list[tuple[float, float]]) -> bool:
    """True for a truly invalid outline (e.g. bowtie), not a CIF keyhole bridge.

    CIF keyholes use a repeated vertex as a cut-line bridge; that is valid CIF and
    still reported by ``closed_ring_description_invalid_reason`` as ``repeated_vertex``
    for diagnostics / explicit keyhole repair, but is not treated as invalid here.
    """

    reason = closed_ring_description_invalid_reason(points)
    return reason is not None and reason != "repeated_vertex"


def closed_ring_description_invalid_reason(points: list[tuple[float, float]]) -> str | None:
    """Return a stable reason code, or ``None`` when the outline is a simple ring.

    Codes:
    - ``repeated_vertex`` — a non-closing vertex repeats (typical CIF keyhole bridge;
      diagnostic / explicit repair only; not an invalid description by itself)
    - ``self_intersecting`` — edges cross or the ring self-touches without a repeated vertex
    """

    if len(points) < 3:
        return None
    if closed_ring_has_repeated_vertex(points):
        return "repeated_vertex"
    if not is_valid_closed_polygon_ring(points):
        return "self_intersecting"
    return None


def is_valid_closed_polygon_ring(points: list[tuple[float, float]]) -> bool:
    """Closed polygon with edges (i, i+1 mod n); reject self-intersection / self-touch and
    duplicate vertices that are not consecutive on the ring."""
    if len(points) >= _EDITOR_RING_SHAPELY_MIN_VERTICES or len(points) > TOPOLOGY_CHECK_MAX_VERTICES:
        return _ring_validity_via_shapely(points)
    return _rust.ring_valid_small(points)


def is_valid_closed_polygon_vertex_move(points: list[tuple[float, float]], vertex_index: int) -> bool:
    """Validate only the topology touched by one moved closed-ring vertex."""
    return _rust.ring_vertex_move(points, vertex_index)


def is_valid_closed_polygon_edge_move(points: list[tuple[float, float]], edge_index: int) -> bool:
    """Validate only the topology touched by one translated closed-ring edge."""
    return _rust.ring_edge_move(points, edge_index)


def collapse_redundant_polyline_vertices(
    points: list[tuple[float, float]],
    *,
    closed: bool = True,
    min_vertices: int = 3,
) -> list[tuple[float, float]]:
    """Drop consecutive duplicates and axis-aligned extra vertices.

    Two neighbors must not share both X and Y. Three neighbors must not share
    the same X or the same Y, which would leave a point that does not change
    the axis-aligned outline.
    """
    return _rust.ring_collapse(points, closed, int(min_vertices))


def is_valid_open_polyline_last_edge(points: list[tuple[float, float]]) -> bool:
    """After appending the last point, the new edge must not cross earlier non-adjacent edges."""
    return _rust.ring_open_last(points)
