"""_core: verify peak."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native
from contour.application.use_cases.processing._core_parts.build_via_vectorization_mask import _ViaCandidate


def _verify_peak(
    *,
    gray: np.ndarray,
    gradient: np.ndarray,
    blob_response: np.ndarray,
    ring_response: np.ndarray,
    cx: int,
    cy: int,
    radii: list[int],
    bright: bool,
    isolation: _IsolationContext,
) -> _ViaCandidate | None:
    return _native.legacy_verify((gray, gradient, blob_response, ring_response), (cx, cy), radii, bright, isolation)


if TYPE_CHECKING:
    from contour.application.use_cases.processing._core_parts.extract_response_peaks import _IsolationContext
