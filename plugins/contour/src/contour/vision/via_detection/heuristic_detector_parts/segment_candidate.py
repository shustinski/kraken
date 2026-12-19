"""heuristic_detector: segment candidate."""

from __future__ import annotations

import numpy as np

from contour.vision.via_detection.config import HeuristicViaDetectorConfig
from contour.vision.via_detection.heuristic_detector_parts.candidate_features import (
    SegmentedCandidate,
)
from contour.vision.via_detection.result import ViaDetection


def _segment_candidate(
    patch: np.ndarray,
    pcx: int,
    pcy: int,
    diameter: int,
    offset: tuple[int, int],
    hypothesis: str,
    config: HeuristicViaDetectorConfig,
    *,
    enforce_rejections: bool = True,
) -> tuple[SegmentedCandidate | None, ViaDetection | None]:
    """Build the local component and return either its data or a typed rejection."""
    from contour._native.backend import via_segment_candidate

    return via_segment_candidate(
        patch, (int(pcx), int(pcy)), (int(diameter), offset), str(hypothesis), config, enforce_rejections
    )
