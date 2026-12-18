"""heuristic_detector: detect vias heuristic."""

from __future__ import annotations

import numpy as np

from contour.vision.via_detection.config import HeuristicViaDetectorConfig
from contour.vision.via_detection.result import DetectionResult


def detect_vias_heuristic(image: np.ndarray, config: HeuristicViaDetectorConfig) -> DetectionResult:
    from contour._native.backend import via_detect_heuristic

    return via_detect_heuristic(image, config)
