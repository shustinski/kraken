"""pipeline: watershed split."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from contour._native import backend
from contour._native.backend import ImageOperation, component_area
from contour._native.backend import pipeline_edge_operation as _native_edge
from contour.utils import ensure_binary_mask


def _odd(value: int, minimum: int = 1) -> int:
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


def _operation_timing_bucket(operation: str) -> str:
    if operation in {"threshold", "adaptive_threshold", "otsu_threshold", "edge_guided_threshold", "color_binarize"}:
        return "threshold_ms"
    if operation in {"morph_open", "morph_close", "erode", "dilate", "gradient", "tophat", "blackhat"}:
        return "morphology_ms"
    return "postprocessing_ms"


def _threshold_mode(name: str) -> int:
    mapping = {
        "binary": cv2.THRESH_BINARY,
        "binary_inv": cv2.THRESH_BINARY_INV,
        "trunc": cv2.THRESH_TRUNC,
        "tozero": cv2.THRESH_TOZERO,
        "tozero_inv": cv2.THRESH_TOZERO_INV,
    }
    return mapping.get(name, cv2.THRESH_BINARY)


def _adaptive_mode(name: str) -> int:
    return cv2.ADAPTIVE_THRESH_GAUSSIAN_C if name == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C


def _morph_shape(name: str) -> int:
    mapping = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    return mapping.get(name, cv2.MORPH_RECT)


def _resize_interpolation(name: str) -> int:
    mapping = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "area": cv2.INTER_AREA,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    return mapping.get(name, cv2.INTER_LINEAR)


def _as_gray(image: np.ndarray) -> np.ndarray:
    return _native_edge(image, "gray", {})


def _as_bgr(image: np.ndarray) -> np.ndarray:
    return _native_edge(image, "bgr", {})


def _color_selection_entries(parameters: dict[str, Any]) -> list[dict[str, Any]]:
    from contour._native.backend import pipeline_color_entries

    return pipeline_color_entries(parameters)


def _color_binarize(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    bgr = _as_bgr(image)
    delta = max(0, min(255, int(parameters.get("delta", 10))))
    color_entries = [entry for entry in _color_selection_entries(parameters) if entry.get("enabled", True)]
    return backend.color_ranges(bgr, [entry["rgb"] for entry in color_entries], delta)


def _binary_fill_holes(image: np.ndarray, _parameters: dict[str, Any]) -> np.ndarray:
    return backend.fill_voids(ensure_binary_mask(image))


def _binary_filter_components(image: np.ndarray, parameters: dict[str, Any], *, metric: str) -> np.ndarray:
    mask = ensure_binary_mask(image)
    minimum = float(parameters.get(f"min_component_{metric}", 0.0) or 0.0)
    maximum = float(parameters.get(f"max_component_{metric}", 0.0) or 0.0)
    if metric == "area":
        return component_area(mask, minimum, maximum)
    return backend.component_perimeter(mask, minimum, maximum)


def _binary_filter_area(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _binary_filter_components(image, parameters, metric="area")


def _binary_filter_perimeter(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _binary_filter_components(image, parameters, metric="perimeter")


def _watershed_split(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    mask = ensure_binary_mask(image)
    return backend.watershed_split(
        mask,
        float(parameters.get("distance_ratio", 0.35)),
        int(parameters.get("min_peak_area", 0) or 0),
        _kernel(parameters),
        int(parameters.get("background_iterations", 1)),
    )


def _kernel(parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(None, "kernel", parameters)


_gaussian_blur = ImageOperation("gaussian_blur")

_median_blur = ImageOperation("median_blur")

_bilateral = ImageOperation("bilateral")
