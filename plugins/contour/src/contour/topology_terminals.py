"""Learn a single via footprint from repeated, observed conductor-end landings."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from shapely import Polygon

if TYPE_CHECKING:
    from contour.topology_detectors import _Edge, _Layer


# Samples in units of end width, centred on the end. Tangential samples are
# symmetric so a reflected counterpart has exactly the reversed column order.
_T = np.array([-0.0, 0.28, 0.63, 0.93, 1.24])
_T = np.r_[-_T[:0:-1], _T][None, :]
_N = np.array([-1.32, -0.88, -0.47, -0.11, 0.16, 0.43, 0.83, 1.21])[:, None]


@dataclass
class _Landing:
    edge: _Edge
    sign: int
    donor_id: int | None
    footprint: Polygon | None
    occupied: bool

    def transform(self, poly: Polygon, *, to_world: bool) -> Polygon:
        from contour._native import backend

        return backend.terminal_transform(self.edge, self.sign, poly, to_world)


def _mask(layer: _Layer, window: Polygon, x, y) -> np.ndarray:
    from contour._native import backend

    return backend.terminal_mask(layer, window, x, y)


def terminal_predictions(
    tips: list[_Edge],
    tracks: _Layer,
    pads: _Layer,
    vias: _Layer,
    coverage: Callable[[Polygon], float],
    check_cancel: Callable[[], None],
) -> Iterator[tuple[Polygon, int, int, float]]:
    from contour._native import backend

    yield from backend.terminal_predictions(tips, tracks, pads, vias, coverage, check_cancel)
