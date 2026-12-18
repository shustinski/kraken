"""marker_consolidation: consolidate wide fragments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


def _consolidate_wide_fragments(
    wide_labels: np.ndarray,
    wide_count: int,
    wide_stats: np.ndarray,
    wide_centroids: np.ndarray,
    ridge_labels: np.ndarray,
    evidence: ConsolidationEvidence,
    *,
    min_marker_area: int,
    wide_interior_radius: float,
) -> tuple[np.ndarray, int]:
    from contour._native.backend import structural_consolidate_wide

    return structural_consolidate_wide(
        wide_labels,
        wide_count,
        wide_stats,
        wide_centroids,
        ridge_labels,
        evidence,
        min_marker_area,
        wide_interior_radius,
    )


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence
