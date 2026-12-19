"""_core: filter vias by conductor."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend
from contour.application.processing import (
    VIA_SEARCH_MODE_TEMPLATE,
    ContourDebugCandidate,
    ContourExtractionSettings,
    normalize_via_search_mode,
)
from contour.domain import PolygonData


def _debug_candidates_from_via_candidates(
    candidates: list[_ViaCandidate],
    *,
    accepted: bool,
    reason: str | None = None,
) -> list[ContourDebugCandidate]:
    debug: list[ContourDebugCandidate] = []
    for index, candidate in enumerate(candidates):
        bbox = _candidate_bbox(candidate)
        area, perimeter, _ = backend.debug_dimensions((candidate.width, candidate.height), 0.0)
        debug.append(
            ContourDebugCandidate(
                contour_index=index,
                bbox=bbox,
                area=area,
                perimeter=perimeter,
                roundness=float(candidate.roundness),
                accepted=bool(accepted),
                reason=reason
                or candidate.reason
                or (f"accepted:{candidate.source}" if accepted else f"rejected:{candidate.source}"),
                source=str(candidate.source),
                score=float(candidate.score),
            )
        )
    return debug


def _candidate_bbox(candidate: _ViaCandidate) -> tuple[int, int, int, int]:
    return backend.hit_box(candidate.center_x, candidate.center_y, candidate.width, candidate.height)


def _should_run_sem_dual_branch(settings: ContourExtractionSettings) -> bool:
    """Return ``True`` when legacy conductor flow should also merge template vias.

    The SEM vision backend uses a separate entry point; dual-branch merging only
    applies on the legacy path so template vias can be combined with conductor masks.
    """

    if str(getattr(settings, "algorithm_backend", "legacy")).lower() == "sem":
        return False
    if settings.object_type == "via" or settings.output_mode == "box":
        return False
    if settings.extraction_profile != "conductors":
        return False
    if normalize_via_search_mode(settings.via_search_mode) != VIA_SEARCH_MODE_TEMPLATE:
        return False
    return bool(settings.via_template_images)


def _build_via_settings_for_dual_branch(settings: ContourExtractionSettings) -> ContourExtractionSettings:
    return replace(
        settings,
        extraction_profile="vias",
        object_type="via",
        output_mode="box",
    )


def _component_map(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    return backend.conductor_components(mask)


def _filter_vias_by_conductor_linearity(vias: list[PolygonData], conductor_mask: np.ndarray) -> list[PolygonData]:
    """Reject likely false vias sitting on long, straight conductor segments."""

    return backend.filter_linear_components(vias, conductor_mask)


def _merge_dual_branch_polygons(
    conductor_polygons: list[PolygonData], via_polygons: list[PolygonData]
) -> list[PolygonData]:
    return backend.merge_branches(conductor_polygons, via_polygons)


def _build_metalization_mask(gray: np.ndarray, settings: ContourExtractionSettings) -> np.ndarray:
    if gray.size == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    from .....vision.metal_recovery import metal_recovery_config_from_settings
    from .....vision.metal_recovery.detector import build_metal_extraction_mask

    cfg = metal_recovery_config_from_settings(settings)
    mask, _dbg = build_metal_extraction_mask(gray, cfg)
    return mask


if TYPE_CHECKING:
    from contour.application.use_cases.processing._core_parts.build_via_vectorization_mask import _ViaCandidate
