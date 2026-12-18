"""marker_consolidation: enclosed conductor basins."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


def _enclosed_conductor_basins(
    evidence: ConsolidationEvidence,
    *,
    min_marker_area: int,
    wide_interior_radius: float,
) -> np.ndarray:
    from contour._native.backend import structural_basins

    return structural_basins(evidence, min_marker_area, wide_interior_radius)


def _basin_has_parallel_ridges(basin: np.ndarray, ridge_labels: np.ndarray) -> bool:
    """True only if two distinct ridges live inside the basin, not merely graze the rim."""
    from contour._native.backend import structural_parallel_basin

    return structural_parallel_basin(basin, ridge_labels)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence
