from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ._native import backend as _native
from .application.processing import ContourDebugCandidate, ContourExtractionSettings
from .domain import PolygonData

RETRIEVAL_MODE_MAP = {
    "RETR_EXTERNAL": cv2.RETR_EXTERNAL,
    "RETR_CCOMP": cv2.RETR_CCOMP,
    "RETR_TREE": cv2.RETR_TREE,
}


APPROXIMATION_MODE_MAP = {
    "CHAIN_APPROX_SIMPLE": cv2.CHAIN_APPROX_SIMPLE,
    "CHAIN_APPROX_NONE": cv2.CHAIN_APPROX_NONE,
}

# Per-centile over the medial axis of the shape, so a thinner section pulls the estimate down.
# Aggregating over interior pixels instead of the medial axis halves the result on every shape:
# most of a fill lies near its boundary, where twice the clearance is far below the true thickness.
POLYGON_WIDTH_METRIC_PERCENTILE = 20.0
# is_valid_closed_polygon_ring is for simplified rings; dense CHAIN_APPROX_NONE borders can false-fail on a grid.
_TOPOLOGY_CHECK_MAX_VERTICES = 192


def estimate_effective_polygon_width_px(
    binary_mask: np.ndarray,
    contour: np.ndarray,
    *,
    percentile: float = POLYGON_WIDTH_METRIC_PERCENTILE,
) -> tuple[float, str]:
    return _native.vector_width(binary_mask, contour, percentile)


def _depth(index: int, hierarchy: np.ndarray, cache: dict[int, int]) -> int:
    return _native.vector_depth(index, hierarchy, cache)


def _match_contour_to_dense_list(
    chain_simple: np.ndarray,
    contour_index: int,
    dense_list: Sequence[np.ndarray],
) -> np.ndarray:
    return _native.vector_match_dense(chain_simple, contour_index, dense_list)


def _raw_contour_for_epsilon_simplify(
    chain_contour: np.ndarray,
    contour_index: int,
    *,
    chain_flag: int,
    dense_list: Sequence[np.ndarray] | None,
    use_dense_for_epsilon: bool,
    index_aligned: bool = False,
) -> np.ndarray:
    return _native.vector_raw(
        chain_contour, contour_index, chain_flag, dense_list, use_dense_for_epsilon, index_aligned
    )


def _cannot_pass_size_filters(
    contour: np.ndarray,
    config: ContourExtractionSettings,
    *,
    is_hole: bool,
) -> bool:
    return _native.vector_cannot_pass(contour, config, is_hole)


def _bbox_box_points(bbox: tuple[int, int, int, int]) -> list[tuple[float, float]]:
    return _native.vector_box_points(bbox)


def _bboxes_overlap(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    return _native.vector_overlap(first, second)


def _suppress_overlapping_vias(polygons: list[PolygonData]) -> list[PolygonData]:
    return _native.vector_suppress_vias(polygons)


def _centered_bbox(
    bbox: tuple[int, int, int, int],
    target_width: int,
    target_height: int,
) -> tuple[int, int, int, int]:
    return _native.vector_centered(bbox, target_width, target_height)


def _size_matches_with_tolerance(actual: int, target: int) -> bool:
    return _native.vector_size_matches(actual, target)


def _aspect_matches_with_tolerance(
    bbox_width: int,
    bbox_height: int,
    target_width: int,
    target_height: int,
) -> bool:
    return _native.vector_aspect_matches(bbox_width, bbox_height, target_width, target_height)


def _matched_fixed_via_bbox(
    bbox: tuple[int, int, int, int],
    config: ContourExtractionSettings,
) -> tuple[int, int, int, int] | None:
    return _native.vector_fixed_via(bbox, config.fixed_via_widths, config.fixed_via_heights)


def _matches_via_size_constraints(bbox_width: int, bbox_height: int, config: ContourExtractionSettings) -> bool:
    return _native.vector_via_size(bbox_width, bbox_height, config)


def _via_roundness_score(contour: np.ndarray, bbox_width: int, bbox_height: int) -> float:
    return _native.vector_roundness(contour, bbox_width, bbox_height)


def _bbox_center_inside(inner_bbox: tuple[int, int, int, int], outer_bbox: tuple[int, int, int, int]) -> bool:
    return _native.vector_center_inside(inner_bbox, outer_bbox)


def _debug_candidates_for_mask(
    mask: np.ndarray, config: ContourExtractionSettings, polygons: list[PolygonData]
) -> list[ContourDebugCandidate]:
    return _native.vector_debug(mask, config, polygons)


def _nearest_contour_index(points: np.ndarray, target: np.ndarray) -> int:
    return _native.vector_nearest(points, target)


def _corner_indices(points: np.ndarray, *, step: int = 2, max_angle: float = 145.0) -> set[int]:
    return set(_native.vector_corners([tuple(point) for point in points.tolist()], step, max_angle))


def _polygon_vertex_angle(
    prev_point: tuple[float, float], current_point: tuple[float, float], next_point: tuple[float, float]
) -> float:
    return _native.vector_vertex_angle(prev_point, current_point, next_point)


def _remove_acute_polygon_vertices(points: list[tuple[float, float]], min_angle: float) -> list[tuple[float, float]]:
    return _native.vector_remove_acute(points, min_angle)


def _adaptive_approximate_contour(contour: np.ndarray, epsilon: float, preserve_corners: bool) -> np.ndarray:
    return _native.vector_adaptive(contour, epsilon, preserve_corners)


def _coords_equal(first: float, second: float, *, tolerance: float = 0.5) -> bool:
    return _native.vector_coords_equal(first, second, tolerance)


def _compress_axis_aligned_vertex_runs(
    points: list[tuple[float, float]],
    *,
    tolerance: float = 0.5,
) -> list[tuple[float, float]]:
    return _native.vector_compress_axes(points, tolerance)


def _dedupe_consecutive_polygon_vertices(
    points: list[tuple[float, float]], *, min_dist: float = 0.35
) -> list[tuple[float, float]]:
    return _native.vector_dedupe(points, min_dist)


def _meets_min_polygon_angle(points: list[tuple[float, float]], min_angle: float) -> bool:
    return _native.vector_meets_angle(points, min_angle)


def _contour_epsilon_value(raw_contour: np.ndarray, config: ContourExtractionSettings) -> float:
    return _native.vector_epsilon(raw_contour, config)


def _finalize_closed_polygon_points(
    points: list[tuple[float, float]],
    raw_contour: np.ndarray,
    _image_shape: tuple[int, int],
    config: ContourExtractionSettings,
) -> list[tuple[float, float]] | None:
    return _native.vector_finalize(points, raw_contour, _image_shape, config)


def _repair_invalid_ring_from_raster(
    points: list[tuple[float, float]],
    raw_contour: np.ndarray,
    image_shape: tuple[int, int],
    config: ContourExtractionSettings,
) -> list[tuple[float, float]] | None:
    return _native.vector_repair_invalid(points, raw_contour, image_shape, config)


def extract_polygons(mask: np.ndarray, settings: ContourExtractionSettings | None = None) -> list[PolygonData]:
    return _native.vector_extract(mask, settings or ContourExtractionSettings())


def extract_polygons_with_debug(
    mask: np.ndarray,
    settings: ContourExtractionSettings | None = None,
) -> tuple[list[PolygonData], list[ContourDebugCandidate]]:
    config = settings or ContourExtractionSettings()
    polygons = extract_polygons(mask, config)
    return polygons, _debug_candidates_for_mask(mask, config, polygons)
