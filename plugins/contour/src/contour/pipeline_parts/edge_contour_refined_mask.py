"""pipeline: edge contour refined mask."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from contour._native.backend import ImageOperation
from contour._native.backend import pipeline_edge_operation as _native_edge

_clahe = ImageOperation("clahe")

_histogram_equalization = ImageOperation("histogram_equalization")

_brightness_contrast = ImageOperation("brightness_contrast")

_brightness = ImageOperation("brightness")

_contrast = ImageOperation("contrast")


def _gamma_correction(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "gamma", parameters)


_threshold = ImageOperation("threshold")

_adaptive_threshold = ImageOperation("adaptive_threshold")

_otsu_threshold = ImageOperation("otsu_threshold")


def _binary_threshold_mode(parameters: dict[str, Any]) -> int:
    threshold_type = str(parameters.get("threshold_type", "binary"))
    if threshold_type == "binary_inv":
        return cv2.THRESH_BINARY_INV
    return cv2.THRESH_BINARY


def _base_threshold_mask(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "base_threshold", parameters)


def _edge_elevation(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "edge_elevation", parameters)


def _edge_mask(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "edge_mask", parameters)


def _edge_contour_refined_mask(
    image: np.ndarray,
    base_mask: np.ndarray,
    correction_band: np.ndarray,
    correction_radius: int,
    parameters: dict[str, Any],
) -> np.ndarray | None:
    from contour._native.backend import pipeline_refine_contours

    return pipeline_refine_contours(image, base_mask, correction_band, correction_radius, parameters)
