"""bright_tophat_dog: local maxima points."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native


def _local_maxima_points(
    response_u8: np.ndarray,
    support: np.ndarray,
) -> list[tuple[float, float, float]]:
    return _native.bright_maxima(response_u8, support)


def _raw_nms(raws: list[_RawStage1], min_dist: float) -> list[_RawStage1]:
    return _native.bright_raw_nms(raws, min_dist)


def _passes_brightness_gate(center_mean: float, cfg: BrightViaDetectorConfig) -> bool:
    return _native.bright_gate(center_mean, cfg)


def _brightness_gate_reason(center_mean: float, cfg: BrightViaDetectorConfig) -> str:
    return _native.bright_gate_reason(center_mean, cfg)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import _RawStage1
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
