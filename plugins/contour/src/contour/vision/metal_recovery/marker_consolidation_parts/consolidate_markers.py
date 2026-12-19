"""marker_consolidation: consolidate markers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import (
    MarkerConsolidationResult,
)


def consolidate_markers(
    ridge_mask: np.ndarray,
    wide_mask: np.ndarray,
    evidence: ConsolidationEvidence,
    *,
    link_ridge: bool,
    link_wide: bool,
    group_bands: bool = False,
    orientation_aware_veto: bool = False,
    separator_aware_combine: bool = False,
    min_marker_area: int = 16,
    wide_interior_radius: float = 4.0,
) -> MarkerConsolidationResult:
    from contour._native.backend import structural_consolidate

    return structural_consolidate(
        ridge_mask,
        wide_mask,
        evidence,
        (
            link_ridge,
            link_wide,
            group_bands,
            orientation_aware_veto,
            separator_aware_combine,
            min_marker_area,
            wide_interior_radius,
        ),
    )


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence
