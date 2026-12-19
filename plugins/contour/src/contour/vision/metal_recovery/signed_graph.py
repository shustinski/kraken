"""Shared signed-affinity graph construction for GASP, MWS and multicuts."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from threading import RLock
from typing import Any

import numpy as np

from .features import MetalStructuralFeatures
from .strategy_contracts import StrategyConfigurationError

_GRAPH_PARAMETER_KEYS = (
    "graph_domain",
    "connectivity",
    "atomic_segmentation_method",
    "atomic_region_scale",
    "minimum_atomic_region_area",
    "intensity_attraction_weight",
    "local_contrast_attraction_weight",
    "orientation_attraction_weight",
    "core_attraction_weight",
    "boundary_repulsion_weight",
    "rim_repulsion_weight",
    "oriented_boundary_repulsion_weight",
    "affinity_normalization",
    "affinity_temperature",
    "minimum_attractive_confidence",
    "minimum_repulsive_confidence",
)
# UI processing is frame-major, so one graph is enough for all four solvers.
# Keeping older full-resolution graphs would retain their feature tensors and
# can consume gigabytes on large SEM frames without improving interactivity.
_SIGNED_GRAPH_CACHE_MAX = 1
_SIGNED_GRAPH_CACHE: OrderedDict[
    tuple[int, tuple[tuple[str, object], ...]],
    tuple[MetalStructuralFeatures, SignedAffinityGraph],
] = OrderedDict()
_SIGNED_GRAPH_CACHE_LOCK = RLock()


def _graph_cache_key(
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> tuple[int, tuple[tuple[str, object], ...]]:
    return (
        id(features),
        tuple((key, parameters.get(key)) for key in _GRAPH_PARAMETER_KEYS),
    )


@dataclass(frozen=True, slots=True)
class SignedAffinityGraph:
    pixel_labels: np.ndarray
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_diagonal_only: np.ndarray
    attraction: np.ndarray
    repulsion: np.ndarray
    node_area: np.ndarray
    node_intensity: np.ndarray
    node_contrast: np.ndarray
    node_orientation: np.ndarray
    node_coherence: np.ndarray
    node_core: np.ndarray
    node_substrate: np.ndarray
    node_centroids: np.ndarray
    attraction_map: np.ndarray
    repulsion_map: np.ndarray
    build_time_ms: float

    @property
    def node_count(self) -> int:
        return int(self.node_area.size - 1)

    @property
    def edge_count(self) -> int:
        return int(self.edge_u.size)


def _region_mean(values: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    from contour._native import backend

    return backend.graph_region_mean(values, labels, count, "float32")


def _absorb_small_regions(labels: np.ndarray, minimum_area: int) -> np.ndarray:
    from contour._native import backend

    return backend.graph_absorb_regions(labels, minimum_area)


def _atomic_partition(
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> np.ndarray:
    from contour._native import backend

    return backend.graph_atomic_partition(features, parameters)


def _pixel_partition(features: MetalStructuralFeatures) -> np.ndarray:
    pixel_count = int(features.gray.size)
    if pixel_count > 1_000_000:
        raise StrategyConfigurationError(
            "Pixel graph would exceed the deterministic in-process safety limit "
            f"({pixel_count:,} nodes). Select Atomic regions; the full-resolution image is still preserved."
        )
    from contour._native import backend

    return backend.metal_pixel_partition(features.gray)


def _edge_samples(
    labels: np.ndarray,
    features: MetalStructuralFeatures,
    connectivity: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from contour._native import backend

    return backend.graph_edge_samples(labels, features, connectivity)


def _aggregate_edges(
    pairs: np.ndarray,
    boundary: np.ndarray,
    rim: np.ndarray,
    persistence: np.ndarray,
    diagonal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from contour._native import backend

    return backend.graph_aggregate(pairs, boundary, rim, persistence, diagonal)


def _edge_debug_map(
    labels: np.ndarray,
    edges: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    from contour._native import backend

    return backend.graph_edge_debug(labels, edges, values)


class SignedAffinityBuilder:
    """Build one normalized signed graph reused unchanged by all graph solvers."""

    def build(
        self,
        features: MetalStructuralFeatures,
        parameters: Mapping[str, Any],
    ) -> SignedAffinityGraph:
        cache_key = _graph_cache_key(features, parameters)
        with _SIGNED_GRAPH_CACHE_LOCK:
            cached = _SIGNED_GRAPH_CACHE.get(cache_key)
            if cached is not None and cached[0] is features:
                _SIGNED_GRAPH_CACHE.move_to_end(cache_key)
                return replace(cached[1], build_time_ms=0.0)

        from contour._native import backend

        graph = backend.graph_build_affinity(features, parameters)
        with _SIGNED_GRAPH_CACHE_LOCK:
            _SIGNED_GRAPH_CACHE[cache_key] = (features, graph)
            _SIGNED_GRAPH_CACHE.move_to_end(cache_key)
            while len(_SIGNED_GRAPH_CACHE) > _SIGNED_GRAPH_CACHE_MAX:
                _SIGNED_GRAPH_CACHE.popitem(last=False)
        return graph


__all__ = ["SignedAffinityBuilder", "SignedAffinityGraph"]
