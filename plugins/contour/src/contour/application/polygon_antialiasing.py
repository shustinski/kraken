from __future__ import annotations

from contour._native import backend as _native

from ..domain import PolygonData

MIN_ANTIALIASING_GRADE = 1
MAX_ANTIALIASING_GRADE = 5


def normalize_antialiasing_grade(value: int | float | str | None) -> int:
    return _native.vector_antialias_grade(value)


def _deduplicate_closed_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return _native.vector_exact_dedupe(points)


def _simplify_closed_ring(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    return _native.vector_simplify_closed(points, epsilon)


def _point_signature(points: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    return _native.vector_point_signature(points)


def _polygon_signature(polygon: PolygonData) -> tuple[object, ...]:
    return _native.vector_antialias_signature(polygon)


def antialias_polygon(polygon: PolygonData, grade: int) -> PolygonData:
    return _native.vector_antialias_polygon(polygon, grade)


def expand_antialias_target_ids(
    polygons: list[PolygonData],
    only_ids: set[int] | None,
) -> set[int] | None:
    return _native.vector_antialias_ids(polygons, only_ids)


def antialias_polygons(
    polygons: list[PolygonData],
    grade: int,
    *,
    only_ids: set[int] | None = None,
) -> tuple[list[PolygonData], bool]:
    return _native.vector_antialias_polygons(polygons, grade, only_ids)
