"""structural_watershed: geodesic label competition."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour.vision.metal_recovery.structural_watershed_parts.wide_interior_markers import _confident_substrate


def _boundary_cost_map(features: _StructuralFeatures, config: StructuralWatershedConfig) -> np.ndarray:
    from contour._native.backend import structural_boundary_cost

    return structural_boundary_cost(features, config)


def _segment_existing_markers(
    features: _StructuralFeatures,
    core_seeds: np.ndarray,
    groove_seeds: np.ndarray,
    *,
    metal_limit: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from contour._native.backend import structural_existing

    return structural_existing(features, core_seeds, groove_seeds, metal_limit)


def _sparse_background_markers(features: _StructuralFeatures, foreground_markers: np.ndarray) -> np.ndarray:
    """High-confidence substrate only. Narrow gaps stay unlabeled for competition."""

    return _confident_substrate(features, foreground_markers)


def _instance_watershed(
    foreground_markers: np.ndarray,
    background_markers: np.ndarray,
    cost: np.ndarray,
    *,
    grow: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    from contour._native.backend import structural_instance

    return structural_instance(foreground_markers, background_markers, cost, grow)


def _geodesic_label_competition(
    foreground_markers: np.ndarray,
    background_markers: np.ndarray,
    cost: np.ndarray,
    *,
    foreground_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-source competition: path cost ≈ distance × (1 + boundary)."""
    from contour._native.backend import structural_geodesic

    return structural_geodesic(foreground_markers, background_markers, cost, foreground_labels)


def _seed_labeled_markers(foreground_labels: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Seed watershed with pre-assigned logical IDs, including disconnected fragments."""
    from contour._native.backend import structural_seed_labels

    return structural_seed_labels(foreground_labels, background, True)


def _seed_markers(foreground: np.ndarray, background: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_seed_labels

    return structural_seed_labels(foreground, background, False)


def _finalize_instance_labels(markers: np.ndarray) -> np.ndarray:
    """Map watershed markers to 0=background, 1..N=instances. Cuts join a neighbor."""
    from contour._native.backend import structural_finalize_labels

    return structural_finalize_labels(markers)


def _restore_instance_fov_edge(labels: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_restore_instances

    return structural_restore_instances(labels)


def _binary_components_as_labels(mask: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_binary_labels

    return structural_binary_labels(mask)


def _instance_fragment_stats(labels: np.ndarray) -> tuple[int, int]:
    from contour._native.backend import structural_instance_stats

    return structural_instance_stats(labels)


def _label_boundary_map(labels: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_boundaries

    return structural_boundaries(labels)


def _restore_fov_edge(mask: np.ndarray) -> np.ndarray:
    """OpenCV watershed paints the image border as a cut; restore FOV-touching metal."""
    from contour._native.backend import structural_restore_binary

    return structural_restore_binary(mask)


def _cost_to_terrain(cost: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_map

    return structural_map(cost, "terrain", {})


def _unit_range(values: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_map

    return structural_map(values, "unit_range", {})


def _to_u8(values: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_map

    return structural_map(values, "to_u8", {})


if TYPE_CHECKING:
    from contour.vision.metal_recovery.structural_watershed_parts.clamped_structural_watershed_config import (
        StructuralWatershedConfig,
    )
    from contour.vision.metal_recovery.structural_watershed_parts.extract_structural_features import _StructuralFeatures
