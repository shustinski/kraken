"""_core: apply via filters."""

from __future__ import annotations

import numpy as np

from contour.application.processing import (
    ContourExtractionSettings,
)
from contour.application.use_cases.processing._core_parts.build_via_vectorization_mask import _ViaCandidate


def _apply_via_filters(
    candidate: _ViaCandidate, settings: ContourExtractionSettings, expected_span: int
) -> _ViaCandidate:
    from contour._native.backend import via_filter_candidate

    return via_filter_candidate(candidate, settings, expected_span)


def _via_candidate_rejection_reason(
    width: float,
    height: float,
    roundness: float,
    settings: ContourExtractionSettings,
    expected_span: int,
) -> str:
    from contour._native.backend import via_rejection_reason

    return via_rejection_reason(width, height, roundness, settings, expected_span)


def _candidate_size_limits(
    settings: ContourExtractionSettings, expected_span: int
) -> tuple[float, float, float, float]:
    from contour._native.backend import via_size_limits

    return via_size_limits(settings, expected_span)


def _via_candidate_radii(settings: ContourExtractionSettings, expected_span: int) -> list[int]:
    from contour._native.backend import via_candidate_radii

    return via_candidate_radii(settings, expected_span)


def _iou_nms(
    candidates: list[_ViaCandidate], *, iou_threshold: float
) -> tuple[list[_ViaCandidate], list[_ViaCandidate]]:
    from contour._native.backend import via_iou_nms

    rows = [(c.center_x, c.center_y, c.width, c.height, c.score) for c in candidates]
    accepted, duplicates = via_iou_nms(rows, float(iou_threshold))
    return [candidates[index] for index in accepted], [candidates[index] for index in duplicates]


def _candidate_iou(first: _ViaCandidate, second: _ViaCandidate) -> float:
    from contour._native.backend import iou

    return iou(
        (first.center_x, first.center_y, first.width, first.height, first.score),
        (second.center_x, second.center_y, second.width, second.height, second.score),
    )


def _render_via_candidates_mask(
    shape: tuple[int, ...],
    candidates: list[_ViaCandidate],
    settings: ContourExtractionSettings,
) -> np.ndarray:
    from contour._native.backend import via_render_candidates

    return via_render_candidates(shape, candidates, settings)


def _rendered_candidate_size(candidate: _ViaCandidate, settings: ContourExtractionSettings) -> tuple[float, float]:
    from contour._native.backend import via_rendered_size

    return via_rendered_size(candidate, settings)
