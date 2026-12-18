"""pipeline: edge guided threshold."""

from __future__ import annotations

from typing import Any

import numpy as np

from contour._native.backend import ImageOperation
from contour._native.backend import pipeline_edge_operation as _native_edge


def _edge_guided_threshold(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "edge_guided_threshold", parameters)


def _morph_op(image: np.ndarray, op_code: int, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "morph", {**parameters, "op_code": op_code})


_erode = ImageOperation("erode")

_dilate = ImageOperation("dilate")

_canny = ImageOperation("canny")
_invert = ImageOperation("invert")
_resize = ImageOperation("resize")
_scale_resize = ImageOperation("scale_resize")
_crop = ImageOperation("crop")
_sharpen = ImageOperation("sharpen")


def _scharr_edges(image: np.ndarray, _parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "scharr", _parameters)


def _auto_canny(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "auto_canny", parameters)


def _log_edges(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "log", parameters)


def _ridge_edges(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "ridge", parameters)


def _structured_edge_operation(image: np.ndarray, _parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "structured", _parameters)


def _phase_congruency_edges(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "phase_congruency", parameters)


def _combined_edges(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "combined", parameters)


def _edge_dispatch(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    return _native_edge(image, "dispatch", parameters)


_denoise = ImageOperation("denoise")
