"""Vector geometry for brush strokes: octagonal caps, booleans, and polygon conversion."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from contour._native import backend as _native

from ..domain import PolygonData

_LOGGER = logging.getLogger(__name__)

QUAD_SEGS_BRUSH_DEFAULT = 8
BRUSH_RING_SIMPLIFY_EPSILON_PX = 1.0
BRUSH_CENTERLINE_SIMPLIFY_TOLERANCE_PX = 0.125


def densify_polyline(points: list[tuple[float, float]], max_segment_length: float) -> list[tuple[float, float]]:
    return _native.vector_densify(points, max_segment_length)


def densify_chain_with_new_vertex(
    chain: list[tuple[float, float]], new_vertex: tuple[float, float], max_segment_length: float
) -> list[tuple[float, float]]:
    return _native.vector_densify_chain(chain, new_vertex, max_segment_length)


def capsule_shape_between_two_points(ax: float, ay: float, bx: float, by: float, diameter: float) -> BaseGeometry:
    """Octagonal-capped stroke between two centres."""

    return brush_stroke_geometry([(ax, ay), (bx, by)], diameter, quad_segs=QUAD_SEGS_BRUSH_DEFAULT)


def _octagon_points(center: tuple[float, float], radius: float) -> list[tuple[float, float]]:
    return _native.vector_octagon(center, radius)


def _half_octagon_cap(
    center: tuple[float, float], direction: tuple[float, float], radius: float
) -> list[tuple[float, float]]:
    return _native.vector_half_cap(center, direction, radius)


def _stroke_endpoint_caps(cleaned: list[tuple[float, float]], radius: float) -> list[Polygon]:
    return _native.vector_caps(cleaned, radius)


def brush_stroke_geometry(points: list[tuple[float, float]], diameter: float, *, quad_segs: int) -> BaseGeometry:
    return _native.vector_brush_stroke(points, diameter, quad_segs)


def polygon_paint_footprint_geom(
    points: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]] | None = None,
) -> BaseGeometry:
    return _native.vector_footprint(points, holes)


def filled_polygon_geometry(points: list[tuple[float, float]]) -> BaseGeometry:
    return _native.vector_filled_geometry(points)


def tool_geometry(points: list[tuple[float, float]], thickness: float | None, *, quad_segs: int) -> BaseGeometry:
    return _native.vector_tool(points, thickness, quad_segs)


def ring_coords_xyz(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return _native.vector_ring_coords(points)


def _dedupe_consecutive_ring_coords(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return _native.vector_ring_dedupe(coords)


def _ring_signed_area(coords: list[tuple[float, float]]) -> float:
    return _native.vector_signed_area(coords)


def _usable_ring_coords(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return _native.vector_usable_coords(points)


def ring_is_valid_for_polygon(points: list[tuple[float, float]]) -> bool:
    return _native.pp_usable(points)


def _polygon_from_points(
    points: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]] | None = None,
) -> Polygon:
    return _native.vector_polygon(points, holes)


def _subtree_geometry(
    node_id: int, polygons_by_id: dict[int, PolygonData], subset: frozenset[int], *, quad_segs: int
) -> BaseGeometry:
    return _native.vector_subtree(node_id, polygons_by_id, subset, quad_segs)


def region_geometry(polygons_by_id: dict[int, PolygonData], polygon_ids_subset: list[int]) -> BaseGeometry:
    return _native.vector_region(polygons_by_id, polygon_ids_subset)


def extract_polygonal_union(geom: BaseGeometry) -> BaseGeometry:
    return _native.vector_polygonal_union(geom)


def geometry_area_components(geom: BaseGeometry) -> list[BaseGeometry]:
    return _native.vector_area_components(geom)


def apply_boolean(
    base: BaseGeometry,
    tool: BaseGeometry,
    *,
    subtract: bool,
) -> tuple[BaseGeometry | None, str | None]:
    return _native.vector_boolean(base, tool, subtract)


def geometry_validation_message(geom: BaseGeometry) -> str | None:
    return _native.vector_validation(geom)


def _simplify_committed_ring(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return _native.vector_simplify_ring(coords, BRUSH_RING_SIMPLIFY_EPSILON_PX)


def simplify_polygonal_geometry(geom: BaseGeometry) -> BaseGeometry:
    return _native.vector_simplify_geometry(geom, BRUSH_RING_SIMPLIFY_EPSILON_PX)


def shapely_to_polygon_data_list(result: BaseGeometry) -> list[PolygonData]:
    return _native.vector_shapely_polygons(result)


@dataclass(frozen=True)
class PreservedPolygonMatchCache:
    """Precomputed preserved footprints for duplicate detection during boolean edits."""

    _entries: tuple[tuple[bool, tuple[int, int, int, int], float, BaseGeometry | None], ...]

    @classmethod
    def from_polygons(cls, preserved_polygons: list[PolygonData]) -> PreservedPolygonMatchCache:
        return cls(_native.vector_preserved_entries(preserved_polygons))


def _bbox_overlap(
    left_bbox: tuple[int, int, int, int],
    right_bbox: tuple[int, int, int, int],
) -> bool:
    return _native.vector_inclusive_overlap(left_bbox, right_bbox)


def polygon_equivalent_preserved(
    poly: PolygonData,
    preserved_polygons: list[PolygonData],
    *,
    match_cache: PreservedPolygonMatchCache | None = None,
) -> bool:
    return _native.vector_equivalent(
        poly, preserved_polygons, match_cache._entries if match_cache is not None else None
    )


def bbox_intersects_geom_bounds(
    tool_bounds: tuple[float, float, float, float], polygon_bbox: tuple[int, int, int, int]
) -> bool:

    return _native.vector_bounds_overlap(tool_bounds, polygon_bbox)


def polygon_footprint_geom(polygon_points: list[tuple[float, float]]) -> BaseGeometry:
    return polygon_paint_footprint_geom(polygon_points)
