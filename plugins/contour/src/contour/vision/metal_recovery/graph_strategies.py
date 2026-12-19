"""GASP, Mutex Watershed, Multicut and Lifted Multicut backends."""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter
from typing import Any

import numpy as np

from contour._native import backend as _native_visuals

from .features import MetalStructuralFeatures, float_map_to_u8
from .gradient_watershed import analyze_metal_presence
from .signed_graph import SignedAffinityBuilder, SignedAffinityGraph
from .strategy_contracts import StrategySegmentation


def _agglomerate(
    node_count: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    attraction: np.ndarray,
    repulsion: np.ndarray,
    *,
    criterion: str,
    minimum_score: float,
    maximum_repulsive_conflict: float | None,
    maximum_operations: int,
    time_limit_seconds: float | None = None,
    initial_partition: np.ndarray | None = None,
) -> tuple[np.ndarray, int, bool]:
    from contour._native import backend

    return backend.graph_agglomerate(
        node_count,
        (edge_u, edge_v, attraction, repulsion),
        (criterion, minimum_score, maximum_repulsive_conflict, maximum_operations, time_limit_seconds),
        initial_partition,
    )


def _mutex_watershed_partition(
    graph: SignedAffinityGraph,
    parameters: Mapping[str, Any],
    lifted_mutex: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, int]:
    from contour._native import backend

    return backend.graph_mutex_partition(graph, parameters, lifted_mutex)


def _multicut_costs(
    attraction: np.ndarray,
    repulsion: np.ndarray,
    parameters: Mapping[str, Any],
) -> np.ndarray:
    from contour._native import backend

    return backend.multicut_costs(attraction, repulsion, parameters)


def _lifted_relations(
    graph: SignedAffinityGraph,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
    *,
    mutex_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from contour._native import backend

    return backend.graph_lifted(graph, features, parameters, mutex_only)


def _partition_labels(graph: SignedAffinityGraph, node_partition: np.ndarray) -> np.ndarray:
    return _native_visuals.graph_partition_labels(graph, node_partition)


def _empty_result(image: np.ndarray) -> StrategySegmentation:
    empty = np.zeros(image.shape, dtype=np.uint8)
    return StrategySegmentation(
        empty, np.zeros(image.shape, dtype=np.int32), empty.astype(np.float32), empty.astype(np.float32)
    )


def _finalize_graph_result(
    strategy: str,
    graph: SignedAffinityGraph,
    node_partition: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
    *,
    solver_ms: float,
    total_started: float,
    debug_data: dict[str, Any],
    extra_debug: dict[str, np.ndarray] | None = None,
) -> StrategySegmentation:
    from contour._native import backend

    classification_started = perf_counter()
    labels, material, consolidated_mask, consolidated_labels = backend.graph_finalize_partition(
        graph,
        node_partition,
        features,
        parameters,
    )
    classification_ms = (perf_counter() - classification_started) * 1000.0
    return StrategySegmentation(
        binary_mask=consolidated_mask,
        instance_labels=consolidated_labels,
        boundary_map=graph.repulsion_map,
        confidence_map=material.confidence_map,
        debug_images={
            f"metal_{strategy}_attractive_affinity": float_map_to_u8(graph.attraction_map),
            f"metal_{strategy}_repulsive_affinity": float_map_to_u8(graph.repulsion_map),
            f"metal_{strategy}_final_labels": _native_visuals.metal_label_preview(consolidated_labels),
            **(extra_debug or {}),
            **material.debug_images,
        },
        debug_data={
            "node_count": graph.node_count,
            "local_edge_count": graph.edge_count,
            "partition_count": _native_visuals.metal_max_label(labels),
            "material_instance_count": _native_visuals.metal_max_label(consolidated_labels),
            **debug_data,
        },
        timings_ms={
            "feature_build": float(features.build_time_ms),
            "graph_construction": float(graph.build_time_ms),
            "solver": solver_ms,
            "material_classification": classification_ms,
            "total": (perf_counter() - total_started) * 1000.0,
        },
    )


def segment_gasp(
    image: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> StrategySegmentation:
    total_started = perf_counter()
    if not analyze_metal_presence(image).has_metal:
        return _empty_result(image)
    graph = SignedAffinityBuilder().build(features, parameters)
    solver_started = perf_counter()
    repulsion = graph.repulsion if bool(parameters.get("use_signed_edges", True)) else np.zeros_like(graph.repulsion)
    node_partition, operations, limited = _agglomerate(
        graph.node_count,
        graph.edge_u,
        graph.edge_v,
        graph.attraction,
        repulsion,
        criterion=str(parameters.get("linkage_criterion", "average")),
        minimum_score=max(
            float(parameters.get("minimum_merge_affinity", 0.05)),
            float(parameters.get("merge_stopping_threshold", 0.0)),
        ),
        maximum_repulsive_conflict=float(parameters.get("maximum_repulsive_conflict", 0.45)),
        maximum_operations=int(parameters.get("maximum_operations", 200000)),
    )
    solver_ms = (perf_counter() - solver_started) * 1000.0
    return _finalize_graph_result(
        "gasp",
        graph,
        node_partition,
        features,
        parameters,
        solver_ms=solver_ms,
        total_started=total_started,
        debug_data={"operations": operations, "operation_limit_reached": limited},
    )


def segment_mutex_watershed(
    image: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> StrategySegmentation:
    total_started = perf_counter()
    if not analyze_metal_presence(image).has_metal:
        return _empty_result(image)
    graph = SignedAffinityBuilder().build(features, parameters)
    lifted = None
    lifted_debug: dict[str, np.ndarray] = {}
    if str(parameters.get("mutex_neighborhood_offsets", "local_plus_long_range")) == "local_plus_long_range":
        lifted_u, lifted_v, _attr, lifted_repulsion, debug = _lifted_relations(
            graph,
            features,
            parameters,
            mutex_only=True,
        )
        lifted = (lifted_u, lifted_v, lifted_repulsion)
        lifted_debug["metal_mutex_watershed_long_range_mutex"] = float_map_to_u8(debug)
    solver_started = perf_counter()
    node_partition, operations = _mutex_watershed_partition(graph, parameters, lifted)
    solver_ms = (perf_counter() - solver_started) * 1000.0
    return _finalize_graph_result(
        "mutex_watershed",
        graph,
        node_partition,
        features,
        parameters,
        solver_ms=solver_ms,
        total_started=total_started,
        debug_data={
            "operations": operations,
            "lifted_mutex_edges": 0 if lifted is None else int(lifted[0].size),
            "attractive_neighborhood_offsets": str(parameters.get("attractive_neighborhood_offsets", "local")),
            "edge_ordering": str(parameters.get("edge_ordering", "descending_confidence")),
        },
        extra_debug=lifted_debug,
    )


def _run_multicut(
    image: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
    *,
    lifted: bool,
) -> StrategySegmentation:
    total_started = perf_counter()
    if not analyze_metal_presence(image).has_metal:
        return _empty_result(image)
    graph = SignedAffinityBuilder().build(features, parameters)
    edge_u = graph.edge_u
    edge_v = graph.edge_v
    attraction = graph.attraction
    repulsion = graph.repulsion
    lifted_count = 0
    extra_debug: dict[str, np.ndarray] = {}
    if lifted and bool(parameters.get("lifted_edges_enabled", True)):
        lifted_u, lifted_v, lifted_attraction, lifted_repulsion, debug = _lifted_relations(
            graph,
            features,
            parameters,
        )
        lifted_count = int(lifted_u.size)
        edge_u, edge_v, attraction, repulsion = _native_visuals.graph_join_lifted(
            (edge_u, edge_v, attraction, repulsion),
            (lifted_u, lifted_v, lifted_attraction, lifted_repulsion),
            (
                float(parameters.get("lifted_attraction_weight", 0.45)),
                float(parameters.get("lifted_repulsion_weight", 0.75)),
            ),
        )
        extra_debug["metal_lifted_multicut_lifted_relations"] = float_map_to_u8(debug)
    costs = _multicut_costs(attraction, repulsion, parameters)
    initial_partition = None
    if str(parameters.get("initialization", "singletons")) == "positive_components":
        from contour._native import backend

        initial_partition = backend.graph_positive_partition(graph.node_count, edge_u, edge_v, costs)
    solver_started = perf_counter()
    node_partition, operations, time_limited = _agglomerate(
        graph.node_count,
        edge_u,
        edge_v,
        *_native_visuals.graph_split_costs(costs),
        criterion="sum",
        minimum_score=float(parameters.get("convergence_tolerance", 0.0)),
        maximum_repulsive_conflict=None,
        maximum_operations=int(parameters.get("maximum_iterations", 200000)),
        time_limit_seconds=float(parameters.get("time_limit_seconds", 30.0)),
        initial_partition=initial_partition,
    )
    solver_ms = (perf_counter() - solver_started) * 1000.0
    name = "lifted_multicut" if lifted else "multicut"
    return _finalize_graph_result(
        name,
        graph,
        node_partition,
        features,
        parameters,
        solver_ms=solver_ms,
        total_started=total_started,
        debug_data={
            "solver": "greedy_additive",
            "initialization": str(parameters.get("initialization", "singletons")),
            "operations": operations,
            "time_limit_reached": time_limited,
            "lifted_edge_count": lifted_count,
        },
        extra_debug=extra_debug,
    )


def segment_multicut(
    image: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> StrategySegmentation:
    return _run_multicut(image, features, parameters, lifted=False)


def segment_lifted_multicut(
    image: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> StrategySegmentation:
    return _run_multicut(image, features, parameters, lifted=True)


__all__ = [
    "segment_gasp",
    "segment_lifted_multicut",
    "segment_multicut",
    "segment_mutex_watershed",
]
