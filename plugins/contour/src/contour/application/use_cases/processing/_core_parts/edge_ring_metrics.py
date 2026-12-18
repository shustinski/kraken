"""_core: edge ring metrics."""

from __future__ import annotations

import numpy as np

from contour._native import backend as _native
from contour.application.processing import (
    ContourExtractionSettings,
)


def _isolation_score(extent: tuple[int, int, int] | None, radius: int) -> float:
    """Map the connected-component extent around the candidate to ``[0, 1]``.

    A via sits on an isolated bright (or dark) island. If the island that
    contains the peak is much larger than the expected via, the peak is most
    likely a trace extension or the corner of a trace and should be penalised.
    """
    return _native.legacy_isolation_score(extent, radius)


def _radial_contrast(gray: np.ndarray, cx: int, cy: int, radius: int, *, bright: bool) -> float:
    return _native.legacy_radial(gray, cx, cy, radius, bright)


def _edge_ring_metrics(gradient: np.ndarray, cx: int, cy: int, radius: int) -> tuple[float, float]:
    """Return (mean ring gradient, angular coverage in [0..1])."""
    return _native.legacy_edge_ring(gradient, cx, cy, radius)


def _angular_coverage(mask: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray, *, sectors: int) -> float:
    return _native.legacy_coverage(mask, grid_x, grid_y, sectors)


def _via_saved_template_arrays(settings: ContourExtractionSettings) -> list[np.ndarray]:
    return _native.legacy_templates(settings)


def _normalize_template_for_matching(image: np.ndarray) -> np.ndarray:
    return _native.legacy_normalize(image)
