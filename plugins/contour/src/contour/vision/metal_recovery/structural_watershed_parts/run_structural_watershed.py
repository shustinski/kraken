"""structural_watershed: run structural watershed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour.vision.metal_recovery.gradient_watershed import (
    GradientWatershedConfig,
)


def run_structural_watershed(
    gray: np.ndarray,
    watershed_config: GradientWatershedConfig | None = None,
    structural_config: StructuralWatershedConfig | None = None,
    *,
    check_presence: bool = True,
) -> StructuralWatershedResult:
    from contour._native.backend import structural_run

    return structural_run(gray, watershed_config, structural_config, check_presence)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.structural_watershed_parts.clamped_structural_watershed_config import (
        StructuralWatershedConfig,
    )
    from contour.vision.metal_recovery.structural_watershed_parts.structural_watershed_config_object import (
        StructuralWatershedResult,
    )
