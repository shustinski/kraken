"""detector: stable local refinement."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend


def _stable_local_refinement(
    gray: np.ndarray,
    config: MetalRecoveryConfig,
    *,
    source_image: np.ndarray | None,
    reference: MetalDetectionResult,
    defer_debug: bool = False,
) -> tuple[MetalDetectionResult | None, float | None, list[int]]:
    """Find a source-filter-stable local mask that still agrees with Auto."""
    return backend.stable_local(gray, config, source_image, reference, defer_debug)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal import MetalDetectionResult
    from contour.vision.metal_recovery.detector_parts.metal_recovery_config import MetalRecoveryConfig
