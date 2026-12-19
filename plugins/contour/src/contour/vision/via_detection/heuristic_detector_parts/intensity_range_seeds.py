"""heuristic_detector: intensity range seeds."""

from __future__ import annotations

import numpy as np

from contour.vision.via_detection.result import ViaDetection


def _local_extrema_seeds(
    response: np.ndarray,
    kernel: np.ndarray,
    pctl: float,
    min_peak: float,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    from contour._native.backend import via_local_extrema

    return via_local_extrema(response, kernel, pctl, min_peak)


def _intensity_range_seeds(
    gray: np.ndarray,
    kernel: np.ndarray,
    value_min: float,
    value_max: float,
    diameter_min: int,
    diameter_max: int,
    *,
    bright: bool,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    from contour._native.backend import via_intensity_seeds

    return via_intensity_seeds(gray, kernel, (value_min, value_max), (diameter_min, diameter_max), bright)


def _grid_suppressed_points(
    pts: list[tuple[int, int]],
    min_dist: int,
    h: int,
    w: int,
) -> list[tuple[int, int]]:
    from contour._native.backend import via_grid_points

    return via_grid_points(pts, int(min_dist), int(h), int(w))


def _merge_seeds(allp: list[tuple[int, int]], min_dist: int, h: int, w: int) -> list[tuple[int, int]]:
    return _grid_suppressed_points(allp, min_dist, h, w)


def _spread_points(pts: list[tuple[int, int]], min_dist: int, h: int, w: int) -> list[tuple[int, int]]:
    return _grid_suppressed_points(pts, min_dist, h, w)


def _dedupe_by_score(dets: list[ViaDetection], min_dist: float) -> list[ViaDetection]:
    from contour._native.backend import via_detection_nms

    rows = [(d.x, d.y, d.score, bool(d.reject_reason and "hard" in d.reject_reason)) for d in dets]
    return [dets[index] for index in via_detection_nms(rows, float(min_dist), False)]


def _nms_simple(dets: list[ViaDetection], dist: int) -> list[ViaDetection]:
    from contour._native.backend import via_detection_nms

    rows = [(d.x, d.y, d.score, bool(d.reject_reason and "hard" in str(d.reject_reason))) for d in dets]
    return [dets[index] for index in via_detection_nms(rows, float(dist), True)]
