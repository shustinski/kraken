"""Cached structural evidence shared by the new segmentation strategies."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class MetalStructuralFeatures:
    gray: np.ndarray
    denoised: np.ndarray
    gradient_x: np.ndarray
    gradient_y: np.ndarray
    gradient_magnitude: np.ndarray
    boundary_strength: np.ndarray
    orientation: np.ndarray
    orientation_coherence: np.ndarray
    orientation_persistence: np.ndarray
    local_contrast: np.ndarray
    core_evidence: np.ndarray
    substrate_evidence: np.ndarray
    rim_evidence: np.ndarray
    build_time_ms: float


_FEATURE_CACHE: dict[tuple[str, float, float], MetalStructuralFeatures] = {}
_FEATURE_CACHE_ITEMS = 3


def _signature(gray: np.ndarray) -> str:
    digest = hashlib.sha1(np.ascontiguousarray(gray).tobytes()).hexdigest()
    return f"{gray.shape[0]}x{gray.shape[1]}:{digest}"


def _normalized(values: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    from contour._native.backend import structural_map

    return structural_map(values, "normalized", {"percentile": percentile})


def clear_metal_feature_cache() -> None:
    _FEATURE_CACHE.clear()


def build_metal_structural_features(
    gray: np.ndarray,
    *,
    smoothing_sigma: float = 1.0,
    orientation_smoothing_sigma: float = 2.0,
) -> MetalStructuralFeatures:
    from contour._native.backend import structural_build_features

    return structural_build_features(gray, smoothing_sigma, orientation_smoothing_sigma)


def float_map_to_u8(values: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_map

    return structural_map(values, "float_u8", {})


__all__ = [
    "MetalStructuralFeatures",
    "build_metal_structural_features",
    "clear_metal_feature_cache",
    "float_map_to_u8",
]
