"""detector: prefer contrast refined legacy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour.vision.metal_recovery.gradient_watershed import (
    gradient_watershed_config_from_object,
)


def _non_hole_count(result: MetalDetectionResult) -> int:
    from contour._native import backend

    return backend.stage_non_hole_count(result)


def _mask_iou(first: np.ndarray | None, second: np.ndarray | None) -> float:
    from contour._native import backend

    return backend.stage_mask_iou(first, second)


def _prefer_contrast_refined_legacy(
    *,
    legacy: MetalDetectionResult,
    refined: MetalDetectionResult,
    watershed: MetalDetectionResult,
) -> bool:
    from contour._native import backend

    return backend.stage_prefer_refined(legacy, refined, watershed)


def _extended_separator_mask(gray: np.ndarray, config: MetalRecoveryConfig) -> np.ndarray | None:
    from contour._native import backend

    return backend.stage_extended_separator(gray, gradient_watershed_config_from_object(config))


if TYPE_CHECKING:
    from contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal import MetalDetectionResult
    from contour.vision.metal_recovery.detector_parts.metal_recovery_config import MetalRecoveryConfig
