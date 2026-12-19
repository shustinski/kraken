"""Adapter for Jannik Irmai et al.'s native Graph Multi-Separator solvers."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from time import perf_counter
from typing import Any

import numpy as np

from contour._native import backend as _native_visuals
from contour.utils import ensure_binary_mask

from .features import MetalStructuralFeatures, float_map_to_u8
from .gradient_watershed import analyze_metal_presence
from .material_classifier import classify_partition_material
from .strategy_contracts import StrategySegmentation, StrategyUnavailableError

_UPSTREAM_COMMIT = "437c651ddf1452452cca4cbc3c0eed2065308486"
_PAIRED_RIM_SAMPLE_STEP = 2
_RIBBON_RECOVERY_MIN_AREA = 20
_RIBBON_RECOVERY_MIN_LENGTH = 12.0
_RIBBON_RECOVERY_MAX_WIDTH = 12.0
_RIBBON_RECOVERY_MIN_ASPECT_RATIO = 2.0


def _paired_rim_core_evidence(features: MetalStructuralFeatures) -> np.ndarray:
    from contour._native import backend

    return backend.paired_rim_core(features)


def _recover_paired_rim_ribbons(
    image: np.ndarray,
    mask: np.ndarray,
    paired_evidence: np.ndarray,
    parameters: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    from contour._native import backend

    return backend.recover_ribbons(image, mask, paired_evidence, parameters)


def _guarded_otsu_fallback(
    image: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
    *,
    total_started: float,
) -> StrategySegmentation | None:
    from contour._native import backend

    fallback = backend.guarded_otsu_fallback(image, features, parameters)
    if fallback is None:
        return None
    mask = fallback["mask"]
    paired_preview = fallback["paired_preview"]
    recovered_ribbons = fallback["recovered_ribbons"]
    return StrategySegmentation(
        binary_mask=mask,
        instance_labels=fallback["labels"],
        boundary_map=features.boundary_strength,
        confidence_map=fallback["confidence_map"],
        debug_images={
            "metal_msp_paired_rim_core": float_map_to_u8(paired_preview),
            "metal_msp_otsu_fallback": mask,
            "metal_msp_recovered_ribbons": ensure_binary_mask(recovered_ribbons),
        },
        debug_data={
            "backend": "opencv-otsu",
            "requested_backend": "JannikIrmai/multi-separator",
            "fallback": "missing_core_paired_rims",
            "paired_rim_core_fraction": fallback["core_fraction"],
            "paired_rim_missing_core_fraction": fallback["missing_fraction"],
            "paired_rim_recovered_components": fallback["recovered_count"],
            "paired_rim_recovery_evidence_limit": fallback["evidence_limit"],
            "paired_rim_recovery_contrast_limit": fallback["contrast_limit"],
            "tile_count": 0,
            "solver_workers": 0,
        },
        timings_ms={
            "feature_build": float(features.build_time_ms),
            "paired_rim_analysis": fallback["analysis_ms"],
            "graph_construction": 0.0,
            "solver": 0.0,
            "native_tile_phase": 0.0,
            "material_classification": fallback["fallback_ms"],
            "total": (perf_counter() - total_started) * 1000.0,
        },
    )


def _native_backend() -> Any:
    try:
        multi_separator = import_module("contour._native.multi_separator")
    except ImportError as exc:
        raise StrategyUnavailableError(
            "Graph Multi-Separator native extension is not built. Reinstall/build the Contour package "
            "with its pybind11 build requirements; no fallback strategy was run."
        ) from exc
    return multi_separator


def _directional_support(evidence: np.ndarray, orientation: np.ndarray, radius: int) -> np.ndarray:
    from contour._native import backend

    return backend.directional_support(evidence, orientation, radius)


def _separator_probability(
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> np.ndarray:
    from contour._native import backend

    return backend.separator_probability(features, parameters)


def _interaction_offsets(parameters: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    from contour._native import backend

    return backend.interaction_offsets(parameters)


def _shift_for_start(values: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    from contour._native import backend

    return backend.shift_for_start(values, dy, dx, fill)


def _line_minimum(values: np.ndarray, offset: np.ndarray) -> np.ndarray:
    from contour._native import backend

    return backend.line_minimum(values, offset)


def _native_costs(
    separator_probability: np.ndarray,
    region_support: np.ndarray,
    parameters: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from contour._native import backend

    return backend.native_costs(separator_probability, region_support, parameters)


def _run_in_chunks(solver: Any, maximum_iterations: int) -> int:
    from contour._native import backend

    return backend.graph_run_solver(solver, maximum_iterations)


def _solve_native(
    vertex_costs: np.ndarray,
    offsets: np.ndarray,
    interaction_costs: np.ndarray,
    parameters: Mapping[str, Any],
) -> tuple[np.ndarray, int, float | None, str]:
    from contour._native import backend

    return backend.solve_native(vertex_costs, offsets, interaction_costs, parameters)


def _solve_native_tiles(
    separator_probability: np.ndarray,
    region_support: np.ndarray,
    parameters: Mapping[str, Any],
) -> tuple[np.ndarray, int, float | None, str, int, float, float, float]:
    from contour._native import backend

    return backend.solve_native_tiles(separator_probability, region_support, parameters)


def _assign_peeled_separator_pixels(
    labels: np.ndarray,
    native_separator: np.ndarray,
    thin_separator: np.ndarray,
) -> np.ndarray:
    from contour._native import backend

    return backend.separator_assign(labels, native_separator, thin_separator)


def _thin_separator_to_one_pixel(separator: np.ndarray) -> np.ndarray:
    from contour._native import backend

    return backend.separator_thin(separator)


def _remove_short_separators(separator: np.ndarray, minimum_length: int) -> np.ndarray:
    from contour._native import backend

    return backend.separator_filter_short(separator, minimum_length)


def _absorb_small_regions(labels: np.ndarray, minimum_area: int) -> np.ndarray:
    from contour._native import backend

    if minimum_area <= 1 or _native_visuals.metal_max_label(labels) <= 0:
        return labels
    return backend.graph_absorb_regions(labels, minimum_area)


_NEIGHBOUR_OFFSETS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _shift_labels(values: np.ndarray, dy: int, dx: int) -> np.ndarray:
    from contour._native import backend

    return backend.shift_for_start(values, dy, dx, 0.0).astype(np.int32)


def _project_material_separators(
    labels: np.ndarray,
    separator: np.ndarray,
    separator_probability: np.ndarray,
    features: MetalStructuralFeatures,
    region_confidence: np.ndarray,
    parameters: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, int]:
    from contour._native import backend

    return backend.separator_project(labels, separator, separator_probability, features, region_confidence, parameters)


def segment_graph_multi_separator(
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

    fallback = _guarded_otsu_fallback(
        image,
        features,
        parameters,
        total_started=total_started,
    )
    if fallback is not None:
        return fallback

    separator_probability = _separator_probability(features, parameters)
    from contour._native import backend

    region_support = backend.separator_region_support(features)
    (
        native_separator,
        iterations,
        objective,
        solver_name,
        tile_count,
        graph_ms,
        solver_ms,
        tile_phase_ms,
    ) = _solve_native_tiles(separator_probability, region_support, parameters)
    labels, separator = backend.separator_partition(
        native_separator,
        int(parameters.get("minimum_separator_length", 4)),
        int(parameters.get("minimum_region_area", 12)),
    )

    classify_started = perf_counter()
    initial_material = classify_partition_material(labels, features, parameters)
    labels, projected_separators, merged_region_pairs = _project_material_separators(
        labels,
        separator,
        separator_probability,
        features,
        initial_material.region_confidence,
        parameters,
    )
    separator_summary = backend.metal_separator_summary(separator, projected_separators)
    material = (
        classify_partition_material(labels, features, parameters)
        if separator_summary["projected_pixels"]
        else initial_material
    )
    classification_ms = (perf_counter() - classify_started) * 1000.0
    return StrategySegmentation(
        binary_mask=material.mask,
        instance_labels=material.instance_labels,
        boundary_map=separator_probability,
        confidence_map=material.confidence_map,
        debug_images={
            "metal_msp_separator_cost": float_map_to_u8(separator_probability),
            "metal_msp_selected_separators": separator_summary["selected"],
            "metal_msp_projected_separators": separator_summary["projected"],
            "metal_msp_remaining_separators": separator_summary["remaining"],
            "metal_msp_regions": _native_visuals.metal_label_preview(labels),
            **material.debug_images,
        },
        debug_data={
            "backend": "JannikIrmai/multi-separator",
            "upstream_commit": _UPSTREAM_COMMIT,
            "solver": solver_name,
            "iterations": iterations,
            "objective": objective,
            "separator_pixels": separator_summary["selected_pixels"],
            "projected_separator_pixels": separator_summary["projected_pixels"],
            "remaining_separator_pixels": separator_summary["remaining_pixels"],
            "merged_metal_region_pairs": merged_region_pairs,
            "region_count": _native_visuals.metal_max_label(labels),
            "tile_count": tile_count,
            "solver_tile_size": int(parameters.get("solver_tile_size", 384)),
            "solver_tile_overlap": int(parameters.get("solver_tile_overlap", 16)),
            "solver_workers": int(parameters.get("solver_workers", 1)),
            "native_tile_phase_ms": tile_phase_ms,
        },
        timings_ms={
            "feature_build": float(features.build_time_ms),
            "graph_construction": graph_ms,
            "solver": solver_ms,
            "native_tile_phase": tile_phase_ms,
            "material_classification": classification_ms,
            "total": (perf_counter() - total_started) * 1000.0,
        },
    )


__all__ = ["segment_graph_multi_separator"]
