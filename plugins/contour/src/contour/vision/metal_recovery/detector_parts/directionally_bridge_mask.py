"""detector: directionally bridge mask."""

from __future__ import annotations

import numpy as np

from contour._native import backend
from contour.utils import ensure_uint8


def _directionally_bridge_mask(
    mask: np.ndarray,
    source_gray: np.ndarray,
    *,
    bridge_px: int,
    min_source_intensity: float,
) -> np.ndarray:
    """Bridge horizontal gaps only when the missing source pixels remain bright."""
    return backend.directional_bridge(ensure_uint8(mask), source_gray, int(bridge_px), min_source_intensity)
