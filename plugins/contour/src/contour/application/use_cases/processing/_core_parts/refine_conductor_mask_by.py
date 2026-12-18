"""_core: refine conductor mask by."""

from __future__ import annotations

from typing import Any

import numpy as np

from contour._native.backend import conductor_helper as _rust_conductor_helper
from contour.application.processing import (
    ContourExtractionSettings,
)
from contour.edge_detection import (
    normalize_edge_method,
)


def _refine_conductor_mask_by_gradient(
    source_image: Any, base_mask: np.ndarray, settings: ContourExtractionSettings
) -> np.ndarray:
    return _rust_conductor_helper(base_mask, "refine", {"source": source_image, "settings": settings})


def _conductor_gradient_elevation(image: np.ndarray, settings: ContourExtractionSettings) -> np.ndarray:
    return _rust_conductor_helper(image, "gradient", {"settings": settings})


def _resolve_conductor_edge_method(settings: ContourExtractionSettings) -> str:
    preferred = settings.conductor_gradient_edge_method or settings.edge_method
    return normalize_edge_method(preferred)


def _resolve_via_edge_method(settings: ContourExtractionSettings) -> str:
    preferred = settings.via_gradient_edge_method or settings.edge_method
    return normalize_edge_method(preferred)


def _via_grayscale(image: Any) -> np.ndarray:
    from contour._native.backend import edge_map

    return edge_map(image, "gray", {})


def _range_mask(gray: np.ndarray, low: int, high: int) -> np.ndarray:
    return _rust_conductor_helper(gray, "range", {"low": low, "high": high})


def _odd_kernel_size(value: float, *, minimum: int = 3) -> int:
    size = max(minimum, round(value))
    if size % 2 == 0:
        size += 1
    return size


def _expected_via_span(settings: ContourExtractionSettings) -> int:
    from contour._native.backend import conductor_expected_span

    return conductor_expected_span(settings)


def _clahe_gray(gray: np.ndarray) -> np.ndarray:
    return _rust_conductor_helper(gray, "clahe", {})


def _normalize_columns(gray: np.ndarray) -> np.ndarray:
    """Column-wise min-max normalization (vectorized)."""
    return _rust_conductor_helper(gray, "normalize_columns", {})


def _via_polarity_scans(settings: ContourExtractionSettings) -> list[tuple[int, int, bool]]:
    from contour._native.backend import conductor_polarity_scans

    return conductor_polarity_scans(settings)


def _intensity_mask(images: list[np.ndarray], low: int, high: int) -> np.ndarray:
    from contour._native.backend import conductor_intensity_mask

    return conductor_intensity_mask(images, low, high)


def _intensity_gate(intensity_mask: np.ndarray, expected_span: int) -> np.ndarray:
    return _rust_conductor_helper(intensity_mask, "intensity_gate", {"expected_span": expected_span})


def _multiscale_blob_response(
    gray: np.ndarray,
    expected_span: int,
    *,
    bright: bool,
    line_suppression: float,
) -> np.ndarray:
    """Combined TopHat/BlackHat (3 scales) and LoG (3 sigmas) response, ``uint8``."""
    return _rust_conductor_helper(
        gray,
        "multiscale_blob",
        {"expected_span": expected_span, "bright": bright, "line_suppression": line_suppression},
    )
