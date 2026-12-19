"""heuristic_detector: debug viz."""

from __future__ import annotations

import numpy as np

from contour._native import backend
from contour.vision.via_detection.result import ViaDetection


def _debug_viz(
    gray: np.ndarray,
    corrected: np.ndarray,
    mbright: np.ndarray,
    mdark: np.ndarray,
    acc: list[ViaDetection],
    below: list[ViaDetection],
    hard: list[ViaDetection],
    d: int,
) -> dict[str, np.ndarray]:
    return backend.via_debug_maps(gray, corrected, (mbright, mdark), (acc, below, hard), d)
