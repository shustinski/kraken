"""detector: refine local candidate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend


def _refine_local_candidate(
    gray: np.ndarray,
    config: MetalRecoveryConfig,
    *,
    source_image: np.ndarray | None,
    candidate: MetalDetectionResult,
    reference: MetalDetectionResult,
    defer_debug: bool = False,
) -> MetalDetectionResult:

    return backend.stage_refine_local(gray, config, source_image, candidate, reference, defer_debug)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal import MetalDetectionResult
    from contour.vision.metal_recovery.detector_parts.metal_recovery_config import MetalRecoveryConfig
