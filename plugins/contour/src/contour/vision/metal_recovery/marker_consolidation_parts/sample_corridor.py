"""marker_consolidation: sample corridor."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour.vision.metal_recovery.marker_consolidation_parts.corridor_boundary_veto import _CorridorSample


def _sample_corridor(
    row_a: int,
    col_a: int,
    row_b: int,
    col_b: int,
    evidence: ConsolidationEvidence,
) -> _CorridorSample | None:
    from contour._native.backend import structural_corridor

    return structural_corridor(row_a, col_a, row_b, col_b, evidence)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence
