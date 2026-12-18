"""marker_consolidation: combine logical markers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


def _combine_logical_markers(
    ridge_labels: np.ndarray,
    wide_labels: np.ndarray,
    evidence: ConsolidationEvidence | None = None,
    *,
    separator_aware: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Keep a wide region unless a real interior separator splits it.

    Ridge count inside the region is evidence, not a reason to drop the plate.
    """
    from contour._native.backend import structural_combine_logical

    return structural_combine_logical(ridge_labels, wide_labels, evidence, separator_aware)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence
