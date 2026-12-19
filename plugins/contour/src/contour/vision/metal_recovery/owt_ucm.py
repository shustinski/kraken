"""Adapter from Contour SEM features to the Berkeley OWT-UCM algorithm."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from contour._native import backend as _native_visuals

from .bsr_owt_ucm import build_bsr_ucm, cut_bsr_hierarchy
from .features import MetalStructuralFeatures, float_map_to_u8
from .gradient_watershed import analyze_metal_presence
from .material_classifier import classify_partition_material
from .strategy_contracts import StrategySegmentation

_BSR_ORIENTATION_BINS = 8


@dataclass(frozen=True, slots=True)
class OrientedWatershedPartition:
    labels: np.ndarray
    boundary_strength: np.ndarray
    dominant_orientation: np.ndarray
    oriented_channels: np.ndarray
    oriented_channels_preview: np.ndarray


def _line_kernel(angle: float, sigma: float) -> np.ndarray:
    from contour._native import backend

    return backend.graph_line_kernel(angle, sigma)


def build_oriented_boundary_channels(
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from contour._native import backend

    return backend.oriented_channels(features, parameters)


def _filter_marker_components(markers: np.ndarray, minimum_area: int) -> np.ndarray:
    from contour._native import backend

    return backend.graph_filter_markers(markers, minimum_area)


def oriented_watershed_partition(
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> OrientedWatershedPartition:
    from contour._native import backend

    return backend.oriented_partition(features, parameters)


def _absorb_small_regions(labels: np.ndarray, minimum_area: int) -> np.ndarray:
    from contour._native import backend

    if minimum_area <= 1 or _native_visuals.metal_max_label(labels) <= 0:
        return labels
    return backend.graph_absorb_regions(labels, minimum_area)


def build_ucm_hierarchy(
    partition: OrientedWatershedPartition,
    parameters: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]]]:
    """Build and cut the original BSR dynamic mean-boundary hierarchy."""
    result = build_bsr_ucm(partition.labels, partition.oriented_channels)
    selected = cut_bsr_hierarchy(
        partition.labels,
        result.hierarchy,
        float(parameters.get("hierarchy_level", 0.2)),
    )
    selected = _absorb_small_regions(selected, int(parameters.get("minimum_output_region_area", 20)))
    return selected, result.ucm, list(result.hierarchy)


def _labels_preview(labels: np.ndarray) -> np.ndarray:
    from contour._native import backend

    return backend.metal_label_preview(labels)


def segment_owt_ucm(
    image: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> StrategySegmentation:
    total_started = perf_counter()
    if not analyze_metal_presence(image).has_metal:
        empty = np.zeros(image.shape, dtype=np.uint8)
        return StrategySegmentation(
            empty,
            np.zeros(image.shape, dtype=np.int32),
            empty.astype(np.float32),
            empty.astype(np.float32),
        )
    partition_started = perf_counter()
    initial = oriented_watershed_partition(features, parameters)
    partition_ms = (perf_counter() - partition_started) * 1000.0
    hierarchy_started = perf_counter()
    selected, ucm, hierarchy = build_ucm_hierarchy(initial, parameters)
    hierarchy_ms = (perf_counter() - hierarchy_started) * 1000.0
    classify_started = perf_counter()
    material = classify_partition_material(selected, features, parameters)
    classification_ms = (perf_counter() - classify_started) * 1000.0
    return StrategySegmentation(
        binary_mask=material.mask,
        instance_labels=material.instance_labels,
        boundary_map=ucm,
        confidence_map=material.confidence_map,
        debug_images={
            "metal_owt_oriented_boundaries": initial.oriented_channels_preview,
            "metal_owt_initial_watershed": _labels_preview(initial.labels),
            "metal_owt_ucm": float_map_to_u8(ucm),
            "metal_owt_selected_hierarchy": _labels_preview(selected),
            **material.debug_images,
        },
        debug_data={
            "backend": "Berkeley OWT-UCM (AGPL-3.0-or-later)",
            "hierarchy": hierarchy,
            "initial_region_count": _native_visuals.metal_max_label(initial.labels),
            "selected_region_count": _native_visuals.metal_max_label(selected),
            "hierarchy_level": float(parameters.get("hierarchy_level", 0.2)),
        },
        timings_ms={
            "feature_build": float(features.build_time_ms),
            "graph_construction": partition_ms,
            "solver": hierarchy_ms,
            "material_classification": classification_ms,
            "total": (perf_counter() - total_started) * 1000.0,
        },
    )


__all__ = [
    "OrientedWatershedPartition",
    "build_oriented_boundary_channels",
    "build_ucm_hierarchy",
    "oriented_watershed_partition",
    "segment_owt_ucm",
]
