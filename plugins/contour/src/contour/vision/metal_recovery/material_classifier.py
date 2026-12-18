"""Deterministic metal/background classification for partition-based methods."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .features import MetalStructuralFeatures


@dataclass(frozen=True, slots=True)
class MaterialClassificationResult:
    mask: np.ndarray
    instance_labels: np.ndarray
    confidence_map: np.ndarray
    region_confidence: np.ndarray
    debug_images: dict[str, np.ndarray]


def _region_mean(values: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    from contour._native import backend

    return backend.graph_region_mean(values, labels, count, "float64")


def classify_partition_material(
    labels: np.ndarray,
    features: MetalStructuralFeatures,
    parameters: Mapping[str, Any],
) -> MaterialClassificationResult:
    from contour._native import backend

    return backend.graph_classify_material(labels, features, parameters)


__all__ = ["MaterialClassificationResult", "classify_partition_material"]
