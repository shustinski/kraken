"""marker_consolidation: extract ridge fragments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import _Fragment


def _extract_ridge_fragments(
    ridge_labels: np.ndarray,
    ridge_count: int,
    stats: np.ndarray,
    centroids: np.ndarray,
    evidence: ConsolidationEvidence,
) -> tuple[_Fragment, ...]:
    from contour._native.backend import structural_extract_fragments

    return structural_extract_fragments(ridge_labels, ridge_count, stats, centroids, evidence)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence
