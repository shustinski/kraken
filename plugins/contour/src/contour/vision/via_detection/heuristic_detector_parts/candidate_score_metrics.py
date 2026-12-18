"""heuristic_detector: candidate score metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour.vision.via_detection.config import HeuristicViaDetectorConfig


def _candidate_score_metrics(
    features: CandidateFeatures,
    config: HeuristicViaDetectorConfig,
    allowed_diameters: list[int],
    line_likeness: float,
) -> dict[str, float]:
    """Return the normalized features and weighted contributions used by the score."""
    from contour._native.backend import via_candidate_score

    return via_candidate_score(features, config, allowed_diameters, float(line_likeness))


if TYPE_CHECKING:
    from contour.vision.via_detection.heuristic_detector_parts.candidate_features import CandidateFeatures
