"""Conductor segmentation: watershed, random walker, graph cut, reconstruction, closed boundary."""

from __future__ import annotations

import numpy as np

from ..._native import backend
from ...utils import ensure_binary_mask, ensure_uint8
from .closed_boundary import closed_boundary_mask
from .gradient_watershed import (
    ConductorSeeds,
    GradientWatershedConfig,
    build_conductor_seeds,
    gradient_watershed_mask,
)
from .structural_watershed import structural_watershed_config_from_object, structural_watershed_mask

_SEEDED_MAX_SIDE = 640
_RANDOM_WALKER_BETA = 90.0
_RANDOM_WALKER_ITERATIONS = 160
_GRAB_CUT_ITERATIONS = 5


def _empty_mask(gray: np.ndarray) -> np.ndarray:
    return np.zeros(gray.shape[:2], dtype=np.uint8)


def _prepare_working_image(
    gray: np.ndarray,
    seeds: ConductorSeeds,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Downsample large frames so iterative solvers stay interactive."""
    return backend.working_image(gray, seeds, _SEEDED_MAX_SIDE)


_MARKER_SEPARATION_PX = 3


def _separated_markers(
    core_seeds: np.ndarray,
    groove_seeds: np.ndarray,
    *,
    max_radius: int = _MARKER_SEPARATION_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Pull dense core/gap labels apart so the unlabeled band can be solved.

    Watershed-style seeds often partition the whole frame.  Random Walker and
    GrabCut then have no free pixels, so β and iteration counts cannot change
    the mask.  Eroding both classes leaves a corridor along the intensity edge.
    """
    return backend.separate(ensure_binary_mask(core_seeds), ensure_binary_mask(groove_seeds), max_radius)


def reconstruction_from_seeds(
    core_seeds: np.ndarray,
    groove_seeds: np.ndarray,
    *,
    erode_px: int = 0,
) -> np.ndarray:
    """Geodesic fill of metal cores, blocked by gap seeds."""
    return backend.reconstruct(ensure_binary_mask(core_seeds), groove_seeds, erode_px)


def random_walker_from_seeds(
    gray: np.ndarray,
    core_seeds: np.ndarray,
    groove_seeds: np.ndarray,
    *,
    beta: float = _RANDOM_WALKER_BETA,
    max_iterations: int = _RANDOM_WALKER_ITERATIONS,
) -> np.ndarray:
    """Solve the random-walker Laplace equation by vectorized Jacobi iteration."""
    core, groove = _separated_markers(core_seeds, groove_seeds)
    if not backend.metal_seed_classes(core, groove):
        return ensure_binary_mask(core_seeds)
    return backend.random_walker(ensure_uint8(gray), core, groove, beta, max_iterations)


def graph_cut_from_seeds(
    gray: np.ndarray,
    core_seeds: np.ndarray,
    groove_seeds: np.ndarray,
    *,
    iterations: int = _GRAB_CUT_ITERATIONS,
) -> np.ndarray:
    """GrabCut with hard core/gap seeds and a reconstructed interior as the FG prior."""
    core, groove = _separated_markers(core_seeds, groove_seeds)
    if not backend.metal_seed_classes(core, groove):
        return ensure_binary_mask(core_seeds)
    return backend.graph_cut(ensure_uint8(gray), core, groove, iterations)


def seeded_segmentation_mask(
    gray: np.ndarray,
    strategy: str,
    config: GradientWatershedConfig,
) -> np.ndarray:
    """Dispatch a seeded conductor algorithm; unknown tokens fall back to watershed."""
    source = ensure_uint8(gray)
    if source.ndim != 2 or source.size == 0:
        return _empty_mask(source)
    if strategy == "gradient_watershed":
        return gradient_watershed_mask(source, config)
    if strategy == "structural_watershed":
        return structural_watershed_mask(
            source,
            config,
            structural_watershed_config_from_object(config),
        )
    if strategy == "closed_boundary":
        return closed_boundary_mask(source, config)

    seeds = build_conductor_seeds(source, config)
    if seeds is None:
        return _empty_mask(source)
    if not seeds.has_both_classes:
        return seeds.fallback_mask()

    working, core, groove = _prepare_working_image(source, seeds)
    if not backend.metal_seed_classes(core, groove):
        return seeds.fallback_mask()

    if strategy == "random_walker":
        mask = random_walker_from_seeds(
            working,
            core,
            groove,
            beta=float(config.random_walker_beta),
            max_iterations=int(config.random_walker_iterations),
        )
    elif strategy == "graph_cut":
        mask = graph_cut_from_seeds(
            working,
            core,
            groove,
            iterations=int(config.graph_cut_iterations),
        )
    else:
        mask = reconstruction_from_seeds(
            core,
            groove,
            erode_px=int(config.reconstruction_erode_px),
        )
    return backend.restore_seeds(mask, seeds)
