"""marker_consolidation: link ridge fragments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


def _link_ridge_fragments(
    ridge_labels: np.ndarray,
    ridge_count: int,
    stats: np.ndarray,
    centroids: np.ndarray,
    evidence: ConsolidationEvidence,
    *,
    orientation_aware_veto: bool = False,
) -> tuple[np.ndarray, tuple[RidgeLink, ...], tuple[RidgeLink, ...], dict[str, int]]:
    from contour._native.backend import structural_link_fragments

    return structural_link_fragments(ridge_labels, ridge_count, stats, centroids, evidence, orientation_aware_veto)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence, RidgeLink
