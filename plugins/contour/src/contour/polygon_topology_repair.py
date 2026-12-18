"""Repair self-intersecting polygon rings without approxPolyDP simplification."""

from __future__ import annotations

import math

import numpy as np

from ._native import backend as _native

_TOPOLOGY_REPAIR_MIN_FILL_IOU = 0.995
_COLLINEAR_ANGLE_EPS_DEG = 0.35


_COLLINEAR_SIN_EPS = math.sin(math.radians(_COLLINEAR_ANGLE_EPS_DEG))


def _dense_contour_points(contour: np.ndarray) -> list[tuple[float, float]]:
    return [(x, y) for x, y in np.asarray(contour, dtype=np.float64).reshape(-1, 2).tolist()]


def _is_collinear_continuation(
    prev_point: tuple[float, float],
    current_point: tuple[float, float],
    next_point: tuple[float, float],
) -> bool:
    # Pure-Python math: this runs once per dense contour vertex, and NumPy scalar calls
    # cost several times more than the arithmetic itself.
    return _native.vector_collinear(prev_point, current_point, next_point)


def _remove_collinear_polygon_vertices(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return _native.vector_remove_collinear(points)


def _localize_rings(
    rings: list[list[tuple[float, float]]],
    shape_hw: tuple[int, int],
    *,
    padding: int = 2,
) -> tuple[list[list[tuple[float, float]]], tuple[int, int], tuple[int, int]]:
    return _native.vector_localize(rings, shape_hw, padding)


def _filled_points_iou(
    left: list[tuple[float, float]],
    right: list[tuple[float, float]],
    shape_hw: tuple[int, int],
) -> float:
    return _native.vector_filled_iou(left, right, shape_hw)


def _candidate_from_contour(contour: np.ndarray, chain_mode: int) -> list[tuple[float, float]] | None:
    return _native.vector_candidate(contour, chain_mode)


def _repair_ring_candidates_from_mask(mask: np.ndarray) -> list[tuple[float, float]] | None:
    return _native.vector_repair_candidates(mask)


def filled_polygon_iou(
    left: list[tuple[float, float]],
    right: list[tuple[float, float]],
    shape_hw: tuple[int, int],
) -> float:
    return _filled_points_iou(left, right, shape_hw)


def repair_ring_from_filled_region(
    *,
    shape_hw: tuple[int, int],
    points: list[tuple[float, float]] | None = None,
    source_contour: np.ndarray | None = None,
    require_fill_iou: bool = True,
    reference_points: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float]] | None:
    return _native.vector_repair(shape_hw, points, source_contour, require_fill_iou, reference_points)
