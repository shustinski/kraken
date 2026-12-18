"""Transverse conductor-band inference from SEM structural evidence.

A ridge is a structural cue, not an instance.  A conductor band is the interval
between a persistent left/right boundary pair along the local normal.  Multiple
ridges inside that interval stay one logical seed unless a separating boundary
or valley splits them.

Ground truth, frame ids, and filenames are never consulted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native

if TYPE_CHECKING:
    from .marker_consolidation import ConsolidationEvidence

_MAX_HALF_EXTENT_PX = 18.0
_PROFILE_SAMPLES = 37
_LONGITUDINAL_OFFSETS = (-4.0, -2.0, 0.0, 2.0, 4.0)
_MIN_BOUNDARY_SCORE = 0.28
_MIN_BAND_WIDTH_PX = 2.5
_SEPARATOR_RELATIVE = 0.35


@dataclass(frozen=True, slots=True)
class BandEvidence:
    intensity: np.ndarray
    ridge_confidence: np.ndarray
    ridge_orientation: np.ndarray
    structure_orientation: np.ndarray
    coherence: np.ndarray
    persistent_edge: np.ndarray
    magnitude: np.ndarray
    rim_response: np.ndarray
    gradient_x: np.ndarray
    gradient_y: np.ndarray


@dataclass(frozen=True, slots=True)
class TransverseProfile:
    offsets: np.ndarray
    intensity: np.ndarray
    magnitude: np.ndarray
    ridge: np.ndarray
    rim: np.ndarray
    boundary: np.ndarray
    crossing: np.ndarray
    coherence: np.ndarray
    origin_row: float
    origin_col: float
    tangent_x: float
    tangent_y: float
    normal_x: float
    normal_y: float


@dataclass(frozen=True, slots=True)
class BoundaryPair:
    left_offset: float
    right_offset: float
    left_score: float
    right_score: float
    width: float
    confidence: float
    boundary_pair_confidence: float = 0.0
    interior_consistency: float = 0.0
    ridge_support: float = 0.0
    orientation_coherence: float = 0.0
    longitudinal_persistence: float = 0.0
    separator_absence: float = 0.0


@dataclass(frozen=True, slots=True)
class BandInferenceStats:
    raw_ridge_count: int = 0
    band_count: int = 0
    grouped_ridge_count: int = 0
    accepted_band_groups: int = 0
    rejected_band_groups: int = 0
    wide_kept_with_multi_ridge: int = 0
    wide_dropped_for_separator: int = 0


def evidence_from_consolidation(source: ConsolidationEvidence) -> BandEvidence:
    return _native.bands_evidence(source)


def sample_transverse_profile(
    evidence: BandEvidence,
    row: float,
    col: float,
    tangent_x: float,
    tangent_y: float,
    *,
    half_extent: float = _MAX_HALF_EXTENT_PX,
    packed: np.ndarray | None = None,
) -> TransverseProfile:
    return _native.bands_sample(evidence, row, col, tangent_x, tangent_y, half_extent, packed)


def _pack_evidence(evidence: BandEvidence) -> np.ndarray:
    return _native.bands_pack(evidence)


def band_score(profile: TransverseProfile) -> np.ndarray:
    return _native.bands_score(profile)


def detect_boundary_pair(profile: TransverseProfile) -> BoundaryPair | None:
    return _native.bands_detect(profile)


def has_separating_boundary(
    profile: TransverseProfile,
    left_offset: float,
    right_offset: float,
    score: np.ndarray | None = None,
) -> bool:
    return _native.bands_separator(profile, left_offset, right_offset, score)


def region_has_internal_separator(region: np.ndarray, evidence: BandEvidence) -> bool:
    return _native.bands_internal_separator(region, evidence)


def infer_band_at(
    evidence: BandEvidence,
    row: float,
    col: float,
) -> tuple[TransverseProfile, BoundaryPair | None]:
    return _native.bands_infer(evidence, row, col)


def group_ridges_by_conductor_band(
    ridge_labels: np.ndarray,
    evidence: BandEvidence,
) -> tuple[np.ndarray, BandInferenceStats, dict[str, np.ndarray]]:
    return _native.bands_group(ridge_labels, evidence)


def _same_conductor_band(
    profile_a: TransverseProfile,
    pair_a: BoundaryPair | None,
    profile_b: TransverseProfile,
    pair_b: BoundaryPair | None,
) -> bool:
    return _native.bands_same(profile_a, pair_a, profile_b, pair_b)


def _near_transverse_candidate(
    profile_a: TransverseProfile,
    pair_a: BoundaryPair | None,
    profile_b: TransverseProfile,
) -> bool:
    return _native.bands_near(profile_a, pair_a, profile_b)


def corridor_has_transverse_separator(
    evidence: BandEvidence,
    row_a: int,
    col_a: int,
    row_b: int,
    col_b: int,
    *,
    edge_veto: float,
) -> bool:
    return _native.bands_corridor(evidence, row_a, col_a, row_b, col_b, edge_veto)


def _remap_line(values: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    return _native.bands_remap(values, rows, cols)


def _unit(values: np.ndarray) -> np.ndarray:
    return _native.bands_unit(values)


def _score_peaks(score: np.ndarray) -> list[int]:
    return _native.bands_score_peaks(score)


def _first_outer_peak(
    score: np.ndarray,
    *,
    start: int,
    end: int,
    take_left: bool,
) -> tuple[int, float] | None:
    return _native.bands_outer_peak(score, start, end, take_left)


def _with_confidence(
    profile: TransverseProfile,
    pair: BoundaryPair,
) -> BoundaryPair:
    return _native.bands_confidence(profile, pair)


def _empty_band_debug(shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    return _native.bands_empty_debug(shape)


def _tangent_at(evidence: BandEvidence, row: float, col: float) -> tuple[float, float]:
    return _native.bands_tangent(evidence, row, col)


def _acute(first: float, second: float) -> float:
    return _native.bands_acute(first, second)


def _find(parent: np.ndarray, item: int) -> int:
    return _native.bands_find(parent, item)


def _union(parent: np.ndarray, left: int, right: int) -> None:
    return _native.bands_union(parent, left, right)


def _remap_by_parent(labels: np.ndarray, parent: np.ndarray) -> np.ndarray:
    return _native.bands_remap_parents(labels, parent)


def _positive_count(labels: np.ndarray) -> int:
    return _native.bands_positive_count(labels)


def _draw_band_tick(
    overlay: np.ndarray,
    profile: TransverseProfile,
    pair: BoundaryPair,
    color: tuple[int, int, int],
) -> None:
    return _native.bands_tick(overlay, profile, pair, color)


def _draw_sample_line(
    overlay: np.ndarray,
    profile: TransverseProfile,
    color: tuple[int, int, int],
) -> None:
    return _native.bands_sample_line(overlay, profile, color)


def _draw_group_line(
    overlay: np.ndarray,
    centroid_a: np.ndarray,
    centroid_b: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    return _native.bands_group_line(overlay, centroid_a, centroid_b, color)
