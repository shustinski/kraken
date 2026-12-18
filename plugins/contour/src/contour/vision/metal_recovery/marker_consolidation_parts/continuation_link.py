"""marker_consolidation: continuation link."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import RidgeLink


def _continuation_link(
    source: _Endpoint,
    target: _Endpoint,
    evidence: ConsolidationEvidence,
    edge_veto: float,
    *,
    dy: float,
    dx: float,
    orientation_aware_veto: bool = False,
) -> RidgeLink | None:
    from contour._native.backend import structural_continuation

    return structural_continuation(source, target, evidence, edge_veto, dy, dx, orientation_aware_veto)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence, _Endpoint
