"""_core: template match candidates."""

from __future__ import annotations

import numpy as np

from contour._native import backend as _native
from contour.application.processing import (
    ContourExtractionSettings,
)
from contour.application.use_cases.processing._core_parts.build_via_vectorization_mask import _ViaCandidate


def _template_match_candidates(
    *,
    gray: np.ndarray,
    gradient: np.ndarray,
    templates: list[np.ndarray],
    gate: np.ndarray,
    radii: list[int],
    expected_span: int,
    settings: ContourExtractionSettings,
    bright: bool,
) -> list[_ViaCandidate]:
    return _native.legacy_match((gray, gradient, templates, gate), (radii, expected_span), settings, bright)
