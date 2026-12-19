"""Lossless via extraction for binary and JPEG-damaged binary masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class BinaryViaComponent:
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    area: float
    circularity: float
    aspect: float


def looks_like_binary_mask(image: np.ndarray) -> bool:
    """Recognize masks without mistaking narrow-range SEM images for masks."""
    from contour._native.backend import via_looks_binary

    return via_looks_binary(image)


def detect_binary_components(
    image: np.ndarray,
    *,
    diameter_min: float,
    diameter_max: float,
    min_area_factor: float,
    max_area_factor: float,
    min_aspect: float,
    max_aspect: float,
    nms_distance: float,
) -> tuple[np.ndarray, list[BinaryViaComponent]]:
    from contour._native.backend import via_binary_components

    return via_binary_components(
        image, (diameter_min, diameter_max), (min_area_factor, max_area_factor), (min_aspect, max_aspect), nms_distance
    )
