"""marker_consolidation: fragment endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import _Endpoint


def _fragment_endpoints(
    *,
    fragment_id: int,
    roi: np.ndarray,
    origin_row: int,
    origin_col: int,
    neighbor_roi: np.ndarray,
    evidence: ConsolidationEvidence,
    centroid_row: float,
    centroid_col: float,
    width_px: float,
    mean_intensity: float,
    mean_ridge: float,
) -> tuple[_Endpoint, ...]:
    from contour._native.backend import structural_endpoints

    return structural_endpoints(
        fragment_id,
        roi,
        (origin_row, origin_col),
        neighbor_roi,
        evidence,
        (centroid_row, centroid_col),
        width_px,
        mean_intensity,
        mean_ridge,
    )


def _two_farthest_points(points: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_farthest

    return structural_farthest(points)


def _principal_extremes(roi: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_principal

    return structural_principal(roi)


def _outward_tangent(
    evidence: ConsolidationEvidence,
    *,
    row: int,
    col: int,
    centroid_row: float,
    centroid_col: float,
) -> tuple[float, float]:
    from contour._native.backend import structural_tangent

    return structural_tangent(evidence, row, col, centroid_row, centroid_col)


def _score_endpoint_pairs(
    endpoints: tuple[_Endpoint, ...],
    evidence: ConsolidationEvidence,
    edge_veto: float,
    *,
    orientation_aware_veto: bool = False,
) -> list[RidgeLink]:
    from contour._native.backend import structural_endpoint_pairs

    return structural_endpoint_pairs(endpoints, evidence, edge_veto, orientation_aware_veto)


def _spatial_buckets(endpoints: tuple[_Endpoint, ...], *, cell: float) -> dict[tuple[int, int], list[int]]:
    from contour._native.backend import structural_spatial_buckets

    return structural_spatial_buckets(endpoints, cell)


def _bucket_neighbors(
    buckets: dict[tuple[int, int], list[int]],
    cell_col: int,
    cell_row: int,
) -> tuple[int, ...]:
    from contour._native.backend import structural_bucket_neighbors

    return structural_bucket_neighbors(buckets, cell_col, cell_row)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import ConsolidationEvidence, RidgeLink
