"""bright_tophat_dog: hard."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native


def _hard(
    center: tuple[float, float],
    bbox: tuple[int, int, int, int],
    area: float,
    circularity: float,
    aspect: float,
    reason: str,
) -> BrightViaDetection:
    return _native.bright_hard(center, bbox, area, circularity, aspect, reason)


if TYPE_CHECKING:
    from contour.vision.via.bright_tophat_dog_parts.bright_via_detection import BrightViaDetection
