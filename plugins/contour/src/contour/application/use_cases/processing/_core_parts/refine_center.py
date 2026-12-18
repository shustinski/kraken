"""_core: refine center."""

from __future__ import annotations

import numpy as np

from contour._native import backend as _native


def _refine_center(gray: np.ndarray, cx: int, cy: int, radius: int, *, bright: bool) -> tuple[float, float]:
    """Return an intensity-weighted centroid in the neighbourhood of ``(cx, cy)``.

    The blob/ring response peaks do not always coincide with the geometric
    centre of a via - they can be pulled towards a neighbouring trace or the
    brighter half of an asymmetric contact. We therefore re-centre each
    candidate on the centroid of the brightest (or darkest for dark vias)
    pixels inside a local window. Movement is clamped so that noisy patches
    cannot teleport the candidate across the image.
    """
    return _native.legacy_refine(gray, cx, cy, radius, bright)
