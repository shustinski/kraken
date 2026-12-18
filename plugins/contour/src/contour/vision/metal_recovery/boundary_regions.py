"""Proof-of-concept: gradient barriers → planar regions → region labels.

Gradient magnitude answers where a physical boundary is.  Metal vs background
is decided later from grayscale, signed profiles, and core anchors.

This module is not a production strategy.  Do not register it on the detector.
It does not read ground truth, frame ids, or filenames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from contour._native import backend as _native

from .gradient_watershed import GradientWatershedConfig
from .structural_watershed import (
    StructuralWatershedConfig,
    _StructuralFeatures,
)

LABEL_METAL = 1
LABEL_BACKGROUND = 2
LABEL_UNKNOWN = 3

_PROFILE_DISTANCES = (2.0, 3.5, 5.0)
_NMS_DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1))


@dataclass(frozen=True, slots=True)
class BarrierNetworkConfig:
    hysteresis_high_percentile: float = 72.0
    hysteresis_low_percentile: float = 42.0
    min_edge_area: int = 8
    min_edge_length: int = 6
    gap_link_px: int = 2
    collapse_parallel_offset_px: int = 2


@dataclass(frozen=True, slots=True)
class RegionLabelConfig:
    core_anchor_pixels: int = 16
    core_anchor_fraction: float = 0.01
    substrate_bg_fraction: float = 0.12
    metal_score_needed: int = 3
    background_score_needed: int = 3


@dataclass(frozen=True, slots=True)
class AdjacencyRecord:
    region_a: int
    region_b: int
    length_px: int
    median_boundary_response: float
    max_boundary_response: float
    orientation_circular_mean: float
    orientation_coherence: float
    side_a_intensity: float
    side_b_intensity: float
    signed_transition: float
    profile_confidence: float


@dataclass(frozen=True, slots=True)
class RegionRecord:
    region_id: int
    area: int
    median_intensity: float
    p10_intensity: float
    p90_intensity: float
    intensity_std: float
    local_contrast_median: float
    core_pixels: int
    core_fraction: float
    substrate_pixels: int
    substrate_fraction: float
    ridge_response_mean: float
    neighbor_median_intensity: float
    intensity_vs_neighbors: float
    core_fraction_vs_neighbors: float


@dataclass
class BarrierNetwork:
    magnitude: np.ndarray
    nms: np.ndarray
    nms_collapsed: np.ndarray
    strong: np.ndarray
    weak: np.ndarray
    linked: np.ndarray
    barrier: np.ndarray


@dataclass
class BoundaryRegionResult:
    barrier_network: BarrierNetwork
    region_ids: np.ndarray
    region_count: int
    regions: list[RegionRecord]
    adjacencies: list[AdjacencyRecord]
    region_labels: np.ndarray
    metal_mask: np.ndarray
    core_seeds: np.ndarray
    substrate_seeds: np.ndarray
    debug_images: dict[str, np.ndarray] = field(default_factory=dict)


def run_boundary_region_poc(
    gray: np.ndarray,
    *,
    structural_config: StructuralWatershedConfig | None = None,
    watershed_config: GradientWatershedConfig | None = None,
    barrier_config: BarrierNetworkConfig | None = None,
    label_config: RegionLabelConfig | None = None,
) -> BoundaryRegionResult:
    return _native.boundary_run(gray, structural_config, watershed_config, barrier_config, label_config)


def build_barrier_network(
    features: _StructuralFeatures,
    config: BarrierNetworkConfig,
) -> BarrierNetwork:
    return _native.boundary_network(features, config)


def extract_planar_regions(barrier: np.ndarray) -> tuple[np.ndarray, int]:
    return _native.boundary_planar(barrier)


def label_regions(
    regions: list[RegionRecord],
    adjacencies: list[AdjacencyRecord],
    config: RegionLabelConfig,
) -> np.ndarray:
    return _native.boundary_labels(regions, adjacencies, config)


def rasterize_metal_mask(region_ids: np.ndarray, region_labels: np.ndarray) -> np.ndarray:
    return _native.boundary_rasterize(region_ids, region_labels)


def _collapse_parallel_duplicates(
    nms: np.ndarray,
    magnitude: np.ndarray,
    across_orientation: np.ndarray,
    *,
    max_offset: int,
) -> np.ndarray:
    return _native.boundary_collapse(nms, magnitude, across_orientation, max_offset)


def _hysteresis_edges(
    nms: np.ndarray,
    magnitude: np.ndarray,
    *,
    high_percentile: float,
    low_percentile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _native.boundary_hysteresis(nms, magnitude, high_percentile, low_percentile)


def _local_contrast(intensity: np.ndarray) -> np.ndarray:
    return _native.boundary_local_contrast(intensity)


def _calm_substrate_seeds(features: _StructuralFeatures, core_seeds: np.ndarray) -> np.ndarray:
    return _native.boundary_substrate(features, core_seeds)


def _region_graph(
    features: _StructuralFeatures,
    region_ids: np.ndarray,
    barrier: np.ndarray,
    core_seeds: np.ndarray,
    substrate: np.ndarray,
    local_contrast: np.ndarray,
) -> tuple[list[RegionRecord], list[AdjacencyRecord]]:
    return _native.boundary_graph(features, region_ids, barrier, core_seeds, substrate, local_contrast)


def _region_intensity_percentiles(
    region_ids: np.ndarray,
    intensity: np.ndarray,
    ids: np.ndarray,
) -> dict[int, tuple[float, float, float]]:
    return _native.boundary_percentiles(region_ids, intensity, ids)


def _build_adjacencies(
    features: _StructuralFeatures,
    region_ids: np.ndarray,
    barrier: np.ndarray,
    intensity: np.ndarray,
) -> list[AdjacencyRecord]:
    return _native.boundary_adjacencies(features, region_ids, barrier, intensity)


def _signed_profile(
    intensity: np.ndarray,
    region_ids: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    across: np.ndarray,
    id_a: int,
    id_b: int,
) -> tuple[float, float, float, float]:
    return _native.boundary_signed(intensity, region_ids, rows, cols, across, id_a, id_b)


def _orient_normal(
    region_ids: np.ndarray,
    row: int,
    col: int,
    nx: float,
    ny: float,
    id_a: int,
    id_b: int,
) -> tuple[float, float] | None:
    return _native.boundary_orient(region_ids, row, col, nx, ny, id_a, id_b)


def _sample_bilinear(values: np.ndarray, row: float, col: float) -> float:
    return _native.boundary_sample(values, row, col)


def _neighbor_relative_stats(
    adjacencies: list[AdjacencyRecord],
    area: np.ndarray,
    intensity_sum: np.ndarray,
    core_count: np.ndarray,
) -> tuple[dict[int, float], dict[int, float]]:
    return _native.boundary_neighbor_stats(adjacencies, area, intensity_sum, core_count)


def _evidence_scores(region: RegionRecord, config: RegionLabelConfig) -> tuple[int, int]:
    return _native.boundary_scores(region, config)


def _adjacency_neighbors(
    adjacencies: list[AdjacencyRecord],
) -> dict[int, list[tuple[int, AdjacencyRecord]]]:
    return _native.boundary_neighbors(adjacencies)


def _to_u8(values: np.ndarray) -> np.ndarray:
    return _native.boundary_u8(values)


def _label_color_overlay(region_ids: np.ndarray, region_labels: np.ndarray) -> np.ndarray:
    return _native.boundary_label_overlay(region_ids, region_labels)


def _region_id_overlay(region_ids: np.ndarray) -> np.ndarray:
    return _native.boundary_region_overlay(region_ids)


def _debug_images(
    features: _StructuralFeatures,
    network: BarrierNetwork,
    region_ids: np.ndarray,
    region_labels: np.ndarray,
    metal_mask: np.ndarray,
    core_seeds: np.ndarray,
    substrate: np.ndarray,
) -> dict[str, np.ndarray]:
    return _native.boundary_debug(features, network, region_ids, region_labels, metal_mask, core_seeds, substrate)
