"""heuristic_detector: score one."""

from __future__ import annotations

import numpy as np

from contour.vision.via_detection.config import HeuristicViaDetectorConfig
from contour.vision.via_detection.result import ViaDetection


def _score_one(
    patch: np.ndarray,
    pcx: int,
    pcy: int,
    d_est: int,
    offset: tuple[int, int],
    hyp: str,
    config: HeuristicViaDetectorConfig,
    gradient_x: np.ndarray,
    gradient_y: np.ndarray,
    gradient_magnitude: np.ndarray,
    allowed_diameters: list[int],
    *,
    enforce_rejections: bool = True,
) -> ViaDetection | None:
    from contour._native.backend import via_score_one

    return via_score_one(
        patch,
        pcx,
        pcy,
        d_est,
        offset,
        str(hyp),
        config,
        gradient_x,
        gradient_y,
        gradient_magnitude,
        allowed_diameters,
        enforce_rejections,
    )
