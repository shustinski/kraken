"""marker_consolidation: corridor boundary veto."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


def _corridor_boundary_veto(
    evidence: ConsolidationEvidence,
    source: _Endpoint,
    target: _Endpoint,
    edge_veto: float,
    *,
    edge_peak: float,
    orientation_aware: bool,
) -> bool:
    from contour._native.backend import structural_boundary_veto

    return structural_boundary_veto(evidence, source, target, edge_veto, edge_peak, orientation_aware)


@dataclass(frozen=True, slots=True)
class _CorridorSample:
    center_intensity: np.ndarray
    center_ridge: np.ndarray
    center_edge: np.ndarray
    center_crossing: np.ndarray
    center_interior: np.ndarray
    edge: np.ndarray
    interior: np.ndarray


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence, _Endpoint
