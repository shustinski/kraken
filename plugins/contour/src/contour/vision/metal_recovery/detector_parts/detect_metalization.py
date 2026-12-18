"""detector: detect metalization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from contour._native import backend
from contour.utils import ensure_uint8
from contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal import (
    MetalDetectionResult,
    _requested_segmentation_strategy,
    materialize_debug_images,
)
from contour.vision.metal_recovery.detector_parts.detect_metalization_explicit import _detect_metalization_explicit
from contour.vision.metal_recovery.detector_parts.prefer_contrast_refined_legacy import (
    _extended_separator_mask,
    _prefer_contrast_refined_legacy,
)
from contour.vision.metal_recovery.detector_parts.refine_local_candidate import _refine_local_candidate
from contour.vision.metal_recovery.gradient_watershed import (
    analyze_metal_presence,
)
from contour.vision.metal_recovery.pipeline_stages import axis_gradient_debug_images


def detect_metalization(
    image: np.ndarray,
    config: MetalRecoveryConfig,
    *,
    source_image: np.ndarray | None = None,
    defer_debug: bool = False,
) -> MetalDetectionResult:
    """Recognize conductors and preserve topology with an automatic dual-path mode."""
    if _requested_segmentation_strategy(config) != "auto":
        return _detect_metalization_explicit(image, config, source_image=source_image, defer_debug=defer_debug)

    if image.ndim == 3:
        gray = cv2.cvtColor(ensure_uint8(image), cv2.COLOR_BGR2GRAY)
    else:
        gray = ensure_uint8(image)
    if gray.size == 0:
        return MetalDetectionResult(params_snapshot=config.to_snapshot())

    return backend.auto_metal(gray, config, source_image, defer_debug)


# Native orchestration uses these existing Python adapters to preserve the
# debug-image factory and configured segmentation providers.
_PROVIDERS = (
    analyze_metal_presence,
    axis_gradient_debug_images,
    materialize_debug_images,
    _extended_separator_mask,
    _prefer_contrast_refined_legacy,
    _refine_local_candidate,
)

if TYPE_CHECKING:
    from contour.vision.metal_recovery.detector_parts.metal_recovery_config import MetalRecoveryConfig
