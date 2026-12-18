"""bright_tophat_dog: center distance index."""

from __future__ import annotations

from contour._native import backend as _native


def _clip01(value: float) -> float:
    return _native.bright_clip(value)


_CenterDistanceIndex = _native.BrightCenterDistanceIndex
