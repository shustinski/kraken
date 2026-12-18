"""marker_consolidation: local wide unions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


def _local_wide_unions(
    wide_count: int,
    stats: np.ndarray,
    centroids: np.ndarray,
    parent: np.ndarray,
    fragment_basin: np.ndarray,
    evidence: ConsolidationEvidence,
) -> int:
    from contour._native.backend import structural_local_wide

    return structural_local_wide(wide_count, stats, centroids, parent, fragment_basin, evidence)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence
