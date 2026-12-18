"""bright_tophat_dog: build isolation map."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native


def _bright_local_peak_mask(gray: np.ndarray, tile_size: int, percentile: float) -> np.ndarray:
    return _native.bright_peak_mask(gray, tile_size, percentile)


def _tiled_percentile_mask(response: np.ndarray, percentile: float, tile_size: int) -> np.ndarray:
    return _native.bright_tiled(response, percentile, tile_size)


def _odd_kernel_size(value: int) -> int:
    return _native.bright_odd(value)


def _build_isolation_map(gray: np.ndarray, max_radius: int) -> tuple[np.ndarray, np.ndarray] | None:
    return _native.bright_isolation(gray, max_radius)


def _isolation_score(
    isolation: tuple[np.ndarray, np.ndarray] | None,
    cx: int,
    cy: int,
    radius: int,
) -> float:
    return _native.bright_isolation_score(isolation, cx, cy, radius)


def _nms_quality(det: BrightViaDetection) -> float:
    return _native.bright_quality(det)


def _raw_nms_rank(raw: _RawStage1) -> float:
    # Via-specific responses take precedence over generic gray-level peaks when
    # two candidates describe the same location. This is a quality ordering,
    # independent of how many candidates exist in the image.
    return _native.bright_raw_rank(raw)


def _metal_mask(gray: np.ndarray) -> np.ndarray:
    return _native.bright_metal(gray)


def _edge_distance_map(gray: np.ndarray) -> np.ndarray:
    return _native.bright_edge_distance(gray)


def _expanded_bbox(center: tuple[float, float], size: float, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    return _native.bright_expanded(center, size, shape)


def _disk_mean(image: np.ndarray, center: tuple[float, float], radius: float) -> float:
    return _native.bright_disk(image, center, radius)


def _disk_mean_f32(data: np.ndarray, center: tuple[float, float], radius: float) -> float:
    return _native.bright_disk_f32(data, center, radius)


def _local_patch(data: np.ndarray, cx: float, cy: float, radius: float) -> np.ndarray:
    return _native.bright_patch(data, cx, cy, radius)


def _bilinear_sample(data: np.ndarray, x_coord: float, y_coord: float) -> float:
    return _native.bright_bilinear(data, x_coord, y_coord)


def _sample_is_inside(data: np.ndarray, x_coord: float, y_coord: float) -> bool:
    return _native.bright_inside(data, x_coord, y_coord)


def _sample_distance(distance_map: np.ndarray, center: tuple[float, float]) -> float:
    return _native.bright_bilinear(distance_map, center[0], center[1])


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import BrightViaDetection, _RawStage1
