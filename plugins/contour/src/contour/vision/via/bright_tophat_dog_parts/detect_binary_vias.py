"""bright_tophat_dog: detect binary vias."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native


def _detect_binary_vias(gray: np.ndarray, cfg: BrightViaDetectorConfig) -> BrightViaDetectionResult:
    return _native.bright_binary(gray, cfg)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import BrightViaDetectionResult
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
