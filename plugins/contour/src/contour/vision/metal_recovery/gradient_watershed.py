"""Marker watershed segmentation for SEM conductors outlined by bright rims.

Global thresholding fails on these images because the bright rims form a third
intensity class: Otsu then splits rim from fill instead of metal from substrate.
Here the two reliable populations seed a watershed instead, and the region
boundary is placed on the intensity edge between them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..._native import backend
from ...utils import ensure_binary_mask, ensure_uint8


@dataclass(frozen=True, slots=True)
class GradientWatershedConfig:
    """Seed levels are expressed as margins around the two Otsu class limits."""

    smoothing_sigma: float = 1.2
    core_margin: float = 23.0
    groove_margin: float = 19.0
    rim_probe_px: int = 2
    seed_speckle_px: int = 1
    valley_span_px: int = 5
    valley_depth: float = 65.0
    random_walker_beta: float = 90.0
    random_walker_iterations: int = 160
    graph_cut_iterations: int = 5
    reconstruction_erode_px: int = 0
    boundary_relief: float = 16.0
    boundary_background_sigma: float = 12.0


@dataclass(frozen=True, slots=True)
class MetalPresenceAnalysis:
    """Interpretable evidence used to reject frames without metallization."""

    has_metal: bool
    robust_intensity_span: float
    coherent_contrast_fraction: float
    largest_coherent_contrast_fraction: float
    local_contrast_limit: float


def analyze_metal_presence(
    gray: np.ndarray,
    *,
    smoothing_sigma: float = 1.0,
) -> MetalPresenceAnalysis:
    """Detect whether a frame has histogram or spatially persistent metal evidence.

    A broad robust histogram alone is sufficient evidence because weak and
    low-area conductors can still occupy very few pixels.  When the histogram
    span is small, coherent local-contrast structures provide an independent
    route to a positive decision.  Empty SEM texture has neither property.
    """
    source = ensure_uint8(gray)
    if source.ndim != 2 or source.size == 0:
        return MetalPresenceAnalysis(False, 0.0, 0.0, 0.0, 0.0)

    return MetalPresenceAnalysis(*backend.smoothed_presence(source, smoothing_sigma))


def _robust_intensity_span(smoothed: np.ndarray) -> float:
    return backend.robust_span(smoothed)


def _analyze_smoothed_metal_presence(smoothed: np.ndarray, robust_span: float) -> MetalPresenceAnalysis:
    return MetalPresenceAnalysis(*backend.metal_presence(smoothed, robust_span))


def clamped_gradient_watershed_config(
    *,
    smoothing_sigma: float = 1.2,
    core_margin: float = 23.0,
    groove_margin: float = 19.0,
    rim_probe_px: int = 2,
    seed_speckle_px: int = 1,
    valley_span_px: int = 5,
    valley_depth: float = 65.0,
    random_walker_beta: float = 90.0,
    random_walker_iterations: int = 160,
    graph_cut_iterations: int = 5,
    reconstruction_erode_px: int = 0,
    boundary_relief: float = 16.0,
    boundary_background_sigma: float = 12.0,
) -> GradientWatershedConfig:
    return GradientWatershedConfig(
        smoothing_sigma=max(0.1, min(8.0, float(smoothing_sigma))),
        core_margin=max(0.0, min(40.0, float(core_margin))),
        groove_margin=max(0.0, min(40.0, float(groove_margin))),
        rim_probe_px=max(1, min(32, int(rim_probe_px))),
        seed_speckle_px=max(0, min(8, int(seed_speckle_px))),
        valley_span_px=max(0, min(16, int(valley_span_px))),
        valley_depth=max(0.0, min(160.0, float(valley_depth))),
        random_walker_beta=max(1.0, min(400.0, float(random_walker_beta))),
        random_walker_iterations=max(8, min(400, int(random_walker_iterations))),
        graph_cut_iterations=max(1, min(16, int(graph_cut_iterations))),
        reconstruction_erode_px=max(0, min(16, int(reconstruction_erode_px))),
        boundary_relief=max(1.0, min(80.0, float(boundary_relief))),
        boundary_background_sigma=max(2.0, min(60.0, float(boundary_background_sigma))),
    )


def gradient_watershed_config_from_object(source: object) -> GradientWatershedConfig:
    return clamped_gradient_watershed_config(
        smoothing_sigma=float(getattr(source, "watershed_smoothing_sigma", 1.2) or 1.2),
        core_margin=float(getattr(source, "watershed_core_margin", 23.0) or 0.0),
        groove_margin=float(getattr(source, "watershed_groove_margin", 19.0) or 0.0),
        rim_probe_px=int(getattr(source, "watershed_rim_probe_px", 2) or 1),
        seed_speckle_px=int(getattr(source, "watershed_seed_speckle_px", 1) or 0),
        valley_span_px=int(getattr(source, "watershed_valley_span_px", 5) or 0),
        valley_depth=float(getattr(source, "watershed_valley_depth", 65.0) or 0.0),
        random_walker_beta=float(getattr(source, "random_walker_beta", 90.0) or 90.0),
        random_walker_iterations=int(getattr(source, "random_walker_iterations", 160) or 160),
        graph_cut_iterations=int(getattr(source, "graph_cut_iterations", 5) or 5),
        reconstruction_erode_px=int(getattr(source, "reconstruction_erode_px", 0) or 0),
        boundary_relief=float(getattr(source, "boundary_relief", 16.0) or 16.0),
        boundary_background_sigma=float(getattr(source, "boundary_background_sigma", 12.0) or 12.0),
    )


def intensity_class_limits(smoothed: np.ndarray) -> tuple[float, float]:
    """Return (substrate limit, metal limit) from a two-level Otsu split."""
    return backend.class_limits(smoothed)


def keep_rim_lined_seeds(
    seeds: np.ndarray,
    smoothed: np.ndarray,
    *,
    rim_level: float,
    probe_px: int,
) -> np.ndarray:
    """Keep enclosed substrate seeds only when a true bright rim lines them.

    Component area and a mean ring intensity are unreliable: a large dark
    conductor centre can satisfy both.  The upper-class rim level makes the
    marker conditional on actual boundary evidence.  At the FOV boundary only
    thin dark regions remain seeds; a broad dark component may be the centre of
    a conductor that continues beyond the frame.
    """
    return backend.rim_seeds(seeds, smoothed, rim_level, probe_px)


def keep_sandwiched_valley_seeds(
    seams: np.ndarray,
    smoothed: np.ndarray,
    *,
    span_px: int,
    flank_delta: float,
    support_level: float | None = None,
) -> np.ndarray:
    """Keep valleys that have brighter metal on two opposite sides.

    A real seam sits between conductors.  The body of a uniform trace is not
    sandwiched by brighter metal: its flanks are the darker substrate, so it
    must not become a gap seed or the whole polygon disappears.
    """
    return backend.valley_support(seams, smoothed, span_px, flank_delta, support_level)


def keep_thin_valley_components(seams: np.ndarray, max_radius: float) -> np.ndarray:
    """Drop valley blobs thicker than a gap, such as the interior of a trace."""
    return backend.thin_components(seams, max_radius)


def _estimate_noise_sigma(smoothed: np.ndarray) -> float:
    return backend.noise_sigma(smoothed)


def _isolated_weak_core_seeds(
    smoothed: np.ndarray,
    *,
    weak_level: float,
    min_contrast: float,
    max_standard_deviation: float,
    probe_px: int,
) -> np.ndarray:
    """Recover bounded uniform traces that have no high-intensity rim seed."""
    return backend.weak_core(smoothed, weak_level, min_contrast, max_standard_deviation, probe_px)


def _coherent_axis_lines(binary: np.ndarray, *, length_px: int) -> np.ndarray:
    """Retain persistent horizontal/vertical evidence while rejecting texture."""
    return backend.axis_lines(binary, length_px)


def _local_metal_core_seeds(
    smoothed: np.ndarray,
    *,
    substrate_limit: float,
    metal_limit: float,
    rim_level: float,
    config: GradientWatershedConfig,
) -> np.ndarray:
    """Fuse high-confidence rim, local-contrast, and bounded weak-region evidence."""
    return backend.core_seeds(smoothed, substrate_limit, metal_limit, rim_level, config)


def narrow_valley_seeds(
    smoothed: np.ndarray,
    *,
    span_px: int,
    depth: float,
) -> np.ndarray:
    """Seed the thin dark seams that separate closely spaced conductors.

    Such a seam never reaches the substrate level, so an absolute dark threshold
    misses it and the two neighbours fuse.  Closing the image with a kernel wider
    than the seam lifts its floor to the flanking metal, and the difference marks
    the seam while leaving wide gaps and shallow surface texture untouched.
    """
    return backend.valley_seeds(smoothed, span_px, depth)


@dataclass(frozen=True, slots=True)
class ConductorSeeds:
    """Metal-core and gap markers shared by seeded conductor algorithms."""

    smoothed: np.ndarray
    core_seeds: np.ndarray
    groove_seeds: np.ndarray
    metal_limit: float

    @property
    def has_both_classes(self) -> bool:
        return bool(np.any(self.core_seeds)) and bool(np.any(self.groove_seeds))

    def fallback_mask(self) -> np.ndarray:
        return ensure_binary_mask((self.smoothed >= self.metal_limit).astype(np.uint8) * 255)


def selective_conductor_recovery(
    confirmed_mask: np.ndarray,
    seeds: ConductorSeeds,
    config: GradientWatershedConfig,
) -> np.ndarray:
    """Fill only suspicious regions supported by coherent conductor boundaries.

    Wide, low-texture conductor interiors can be unlabeled by both seed classes
    and then assigned to the substrate by watershed.  Long ridge/trench pairs
    partition those uncertain pixels into local regions.  A region is recovered
    only when it already contains confirmed metal and its boundary is lined more
    strongly by the metal-side bright ridge than by the substrate-side trench.
    Trusted groove seeds remain hard barriers after recovery.
    """
    return backend.selective_recovery(ensure_binary_mask(confirmed_mask), seeds, config)


def build_conductor_seeds(
    gray: np.ndarray,
    config: GradientWatershedConfig,
    *,
    check_presence: bool = True,
) -> ConductorSeeds | None:
    """Build rim-lit metal cores and gap seeds, or None for an empty frame."""
    source = ensure_uint8(gray)
    if source.ndim != 2 or source.size == 0:
        return None

    return backend.conductor_seeds(source, config, check_presence)


def gradient_watershed_mask(
    gray: np.ndarray,
    config: GradientWatershedConfig,
    *,
    check_presence: bool = True,
    refine: bool = True,
) -> np.ndarray:
    """Grow bright metal cores until they meet gap seeds; return the metal mask."""
    source = ensure_uint8(gray)
    if source.ndim != 2 or source.size == 0:
        return np.zeros(source.shape[:2], dtype=np.uint8)

    return backend.gradient_mask(source, config, check_presence, refine)


def gradient_watershed_mask_from_seeds(
    gray: np.ndarray,
    seeds: ConductorSeeds,
) -> np.ndarray:
    """Run the baseline watershed with already-built hard seed classes."""
    source = ensure_uint8(gray)
    if source.ndim != 2 or source.size == 0:
        return np.zeros(source.shape[:2], dtype=np.uint8)
    if not seeds.has_both_classes:
        return seeds.fallback_mask()

    return backend.watershed_from_seeds(source, seeds.core_seeds, seeds.groove_seeds)
