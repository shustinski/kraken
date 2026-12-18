"""bright_tophat_dog: score bright via candidates."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native


def score_bright_via_candidates(
    prepared: BrightViaPreparedCandidates, config: BrightViaDetectorConfig
) -> BrightViaDetectionResult:
    return _native.bright_score(prepared, config)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import (
        BrightViaDetectionResult,
        BrightViaPreparedCandidates,
    )
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
