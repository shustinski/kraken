"""bright_tophat_dog: score one candidate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native


def _score_one_candidate(
    *,
    raw: _RawStage1,
    gray: np.ndarray,
    gray_f32: np.ndarray,
    processed: np.ndarray,
    processed_f32: np.ndarray,
    radial_f32: np.ndarray,
    tophat: np.ndarray,
    tophat_f32: np.ndarray,
    dog: np.ndarray,
    dog_f32: np.ndarray,
    metal_mask: np.ndarray,
    edge_distance: np.ndarray,
    cfg: BrightViaDetectorConfig,
    metal_mode: str,
    nominal_diameter: float,
    nominal_radius: float,
    min_area: float,
    max_area: float,
    isolation: tuple[np.ndarray, np.ndarray] | None,
    debug: _CandidateDebugMaps,
) -> BrightViaDetection | None:
    return _native.bright_score_one(
        raw,
        (
            gray,
            gray_f32,
            processed,
            processed_f32,
            radial_f32,
            tophat,
            tophat_f32,
            dog,
            dog_f32,
            metal_mask,
            edge_distance,
        ),
        cfg,
        (metal_mode, (nominal_diameter, nominal_radius, min_area, max_area)),
        isolation,
        debug,
    )


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import (
        BrightViaDetection,
        _CandidateDebugMaps,
        _RawStage1,
    )
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
