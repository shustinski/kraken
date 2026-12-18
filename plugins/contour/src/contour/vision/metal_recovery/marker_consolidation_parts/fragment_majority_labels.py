"""marker_consolidation: fragment majority labels."""

from __future__ import annotations

import numpy as np


def _fragment_majority_labels(
    component_labels: np.ndarray,
    component_count: int,
    region_labels: np.ndarray,
) -> np.ndarray:
    from contour._native.backend import structural_majority_labels

    return structural_majority_labels(component_labels, component_count, region_labels)
