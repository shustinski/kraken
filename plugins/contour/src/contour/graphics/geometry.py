"""Pure geometry helpers used by the polygon editor."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtGui import QColor, QPainterPath

from contour._native import backend as _native

from ..domain import PolygonData
from ..domain.polygon_ring import (
    is_valid_closed_polygon_ring as is_valid_closed_polygon_ring,
)
from ..domain.polygon_ring import (
    is_valid_open_polyline_last_edge as is_valid_open_polyline_last_edge,
)


def _distance_to_segment(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    return _native.clipboard_distance(point, start, end)


def _points_different(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return _native.clipboard_points_different([first], [second])


def _polygon_points_different(first: list[tuple[float, float]], second: list[tuple[float, float]]) -> bool:
    return _native.clipboard_points_different(first, second)


def _polygon_data_rect(polygon: PolygonData) -> QRectF:
    return QRectF(*_native.clipboard_points_rect(polygon.points, polygon.bbox)).normalized()


def _polygons_center(polygons: list[PolygonData]) -> QPointF:
    return QPointF(*_native.clipboard_center([polygon.bbox for polygon in polygons]))


def _path_for_polygon(polygon: PolygonData) -> QPainterPath:
    path = QPainterPath()
    if not polygon.points:
        return path
    if polygon.shape_hint == "box" or polygon.category == "via":
        path.addEllipse(_polygon_data_rect(polygon))
        return path
    path.moveTo(polygon.points[0][0], polygon.points[0][1])
    for x_coord, y_coord in polygon.points[1:]:
        path.lineTo(x_coord, y_coord)
    if len(polygon.points) > 2:
        path.closeSubpath()
    return path


_CONTRAST_OBJECT_PALETTE = (
    "#e6194b",
    "#3cb44b",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6",
    "#bfef45",
    "#469990",
    "#dcbeff",
    "#9a6324",
    "#ffe119",
)


def _bbox_distance_squared(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    return _native.clipboard_bbox_distance(first, second)


def _color_distance_squared(first: str, second: str) -> int:
    first_color = QColor(first)
    second_color = QColor(second)
    return sum(
        (first_channel - second_channel) ** 2
        for first_channel, second_channel in zip(
            first_color.getRgb()[:3],
            second_color.getRgb()[:3],
            strict=True,
        )
    )


def _grid_cells_for_bbox(
    bbox: tuple[int, int, int, int],
    cell_size: float,
    *,
    margin: float = 0.0,
) -> Iterator[tuple[int, int]]:
    yield from _native.clipboard_grid(bbox, cell_size, margin)


def _contrasting_object_colors(
    polygons: Iterable[PolygonData],
    frame_size: tuple[float, float],
) -> dict[int, str]:
    return _native.clipboard_colors(list(polygons), frame_size, list(_CONTRAST_OBJECT_PALETTE))


def _stable_layer_color(layer_index: int) -> str:
    hue = (45 + int(layer_index) * 97) % 360
    color = QColor()
    color.setHsv(hue, 170, 255)
    return color.name()


def _snap_to_45(start: QPointF, target: QPointF) -> QPointF:
    return QPointF(*_native.clipboard_snap((start.x(), start.y()), (target.x(), target.y())))


def _centered_rect(center: QPointF, width: float, height: float) -> QRectF:
    return QRectF(*_native.clipboard_centered((center.x(), center.y()), width, height))


def _measurement_label_position(start: QPointF, end: QPointF) -> QPointF:
    return QPointF(*_native.clipboard_label((start.x(), start.y()), (end.x(), end.y())))


def _bbox_from_points(points: list[tuple[float, float]], padding: int = 0) -> tuple[int, int, int, int]:
    return _native.vector_bbox_points(points, padding)


def _union_bbox(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    return _native.vector_union_boxes(boxes)


def _bboxes_intersect(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    return _native.vector_overlap(first, second)


def _polygon_reference_point(polygon: PolygonData) -> tuple[float, float]:
    return _native.clipboard_center([polygon.bbox])


def _polygon_contains_point(polygon: PolygonData, point: tuple[float, float]) -> bool:
    return _native.pp_contains(polygon, point)


def _smallest_containing_polygon(polygon: PolygonData, candidates: list[PolygonData]) -> PolygonData | None:
    return _native.clipboard_smallest(polygon, candidates)


def resolve_hover_polygon_id(
    polygons_by_id: dict[int, PolygonData],
    hole_children_by_parent: dict[int, list[PolygonData]],
    scene_x: float,
    scene_y: float,
    *,
    contours_by_id: dict[int, np.ndarray] | None = None,
) -> int | None:
    """Pick the smallest polygon under the pointer, preferring holes over outer metal."""
    from contour._native.backend import resolve_hover

    return resolve_hover(polygons_by_id, hole_children_by_parent, float(scene_x), float(scene_y), contours_by_id)


def resolve_conductor_hover_target_id(
    polygons_by_id: dict[int, PolygonData], hovered_polygon_id: int | None
) -> int | None:
    """Return the polygon id whose outline should glow on hover."""
    if hovered_polygon_id is None:
        return None
    if hovered_polygon_id not in polygons_by_id:
        return None
    return hovered_polygon_id


def _clip_bbox_to_scene(bbox: tuple[int, int, int, int], scene_rect: QRectF) -> tuple[int, int, int, int]:
    return _native.clipboard_clip_bbox(
        bbox, (scene_rect.left(), scene_rect.top(), scene_rect.right(), scene_rect.bottom())
    )


def _fill_polygon_on_mask(
    mask: np.ndarray, points: list[tuple[float, float]], origin: tuple[int, int], value: int = 255
) -> None:
    return _native.vector_fill(mask, points, origin, value)


def _draw_polygon_outline_on_mask(
    mask: np.ndarray, points: list[tuple[float, float]], origin: tuple[int, int], value: int = 255
) -> None:
    return _native.vector_outline(mask, points, origin, value)


def _draw_stroke_on_mask(
    mask: np.ndarray, points: list[tuple[float, float]], origin: tuple[int, int], thickness: float
) -> None:
    return _native.vector_stroke_mask(mask, points, origin, thickness)


def _polygon_depth_for_render(
    polygon: PolygonData,
    polygons_by_id: dict[int, PolygonData],
    cache: dict[int, int],
) -> int:
    return _native.vector_render_depth(polygon, polygons_by_id, cache)


def _render_polygon_collection_on_mask(mask: np.ndarray, polygons: list[PolygonData], origin: tuple[int, int]) -> None:
    return _native.vector_render(mask, polygons, origin)


def _uses_cif_paint_parent(polygon: PolygonData) -> bool:
    return _native.vector_uses_paint(polygon)


def _contour_depth(contour_index: int, hierarchy: np.ndarray, cache: dict[int, int]) -> int:
    return _native.vector_depth(contour_index, hierarchy, cache)


def _polygons_from_mask(mask: np.ndarray, origin: tuple[int, int]) -> list[PolygonData]:
    return _native.vector_mask_polygons(mask, origin)
