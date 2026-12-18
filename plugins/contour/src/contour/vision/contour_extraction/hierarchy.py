"""Build hierarchical polygon list from a filled (segmentation) mask."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..._native import backend
from ..schemas import HierarchicalComponent

try:
    from ...utils import ensure_uint8
except ImportError:  # pragma: no cover
    from ..io_normalize import ensure_uint8_local as ensure_uint8


def build_hierarchy_from_mask(
    mask: np.ndarray,
    *,
    epsilon: float = 1.0,
) -> tuple[Sequence[np.ndarray] | np.ndarray, list[HierarchicalComponent]]:
    """``RETR_TREE`` on binarized mask; returns simplified contours + metadata."""

    return backend.sem_hierarchy(ensure_uint8(mask), epsilon, HierarchicalComponent)
