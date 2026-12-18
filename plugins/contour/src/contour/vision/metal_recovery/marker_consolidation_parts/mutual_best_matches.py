"""marker_consolidation: mutual best matches."""

from __future__ import annotations

from typing import TYPE_CHECKING


def _mutual_best_matches(
    scored: list[RidgeLink],
    *,
    endpoint_count: int,
) -> tuple[tuple[RidgeLink, ...], tuple[RidgeLink, ...], dict[str, int]]:
    from contour._native.backend import structural_mutual

    return structural_mutual(scored)


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import RidgeLink
