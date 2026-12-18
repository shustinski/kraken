"""bright_tophat_dog: prepare bright via candidates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native


def prepare_bright_via_candidates(image: np.ndarray, config: BrightViaDetectorConfig) -> BrightViaPreparedCandidates:
    return _native.bright_prepare(image, config)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import BrightViaPreparedCandidates
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detector_config import BrightViaDetectorConfig
