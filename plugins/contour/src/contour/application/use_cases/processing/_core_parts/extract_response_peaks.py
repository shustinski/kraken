"""_core: extract response peaks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from contour._native import backend as _native


def _log_blob_response(gray: np.ndarray, expected_span: int, *, bright: bool) -> np.ndarray:
    return _native.legacy_blob(gray, expected_span, bright)


def _ring_template_response(gradient: np.ndarray, radii: list[int]) -> np.ndarray:
    """Maximum response of circle-template matched against gradient elevation."""
    return _native.legacy_ring_response(gradient, radii)


def _extract_response_peaks(response: np.ndarray, *, min_distance: int) -> list[tuple[int, int]]:
    """Return list of ``(y, x)`` local maxima with NMS, sorted by descending value."""
    return _native.legacy_peaks(response, min_distance)


@dataclass(frozen=True, slots=True)
class _IsolationContext:
    """Labels / stats of the foreground mask used to reject trace-like shapes.

    ``active`` is ``False`` when the user-provided intensity range covers most
    of the image (so the connected-component gate would wrongly reject
    everything) or when there is nothing to anchor on.
    """

    active: bool
    labels: np.ndarray
    stats: np.ndarray


def _build_isolation_context(intensity_mask: np.ndarray, gray: np.ndarray, *, bright: bool) -> _IsolationContext:
    """Compute connected-component labels for the bright/dark anchor mask."""
    return _native.legacy_context(intensity_mask, gray, bright)


def _component_extent(isolation: _IsolationContext, cx: int, cy: int) -> tuple[int, int, int] | None:
    """Return (area, width, height) of the component at (cx, cy), or ``None``."""
    return _native.legacy_extent(isolation, cx, cy)
