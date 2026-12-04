"""Learn a single via footprint from repeated, observed conductor-end landings."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from shapely import Polygon, intersects_xy
from shapely.affinity import affine_transform, scale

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
        e, s = self.edge, self.sign
        x, y = e.point(e.length / 2, 0)
        if to_world:
            affine = (e.length * s * e.ux, e.length * e.nx, e.length * s * e.uy, e.length * e.ny, x, y)
        else:
            ux, uy, nx, ny = s * e.ux / e.length, s * e.uy / e.length, e.nx / e.length, e.ny / e.length
            affine = (ux, uy, nx, ny, -(x * ux + y * uy), -(x * nx + y * ny))
        return affine_transform(poly, affine)


def _mask(layer: _Layer, window: Polygon, x, y) -> np.ndarray:
    mask = np.zeros(x.shape, dtype=bool)
    for _, polygon in layer.nearby(window):
        mask |= intersects_xy(polygon, x, y)
    return mask


def terminal_predictions(
    tips: list[_Edge],
    tracks: _Layer,
    pads: _Layer,
    vias: _Layer,
    coverage: Callable[[Polygon], float],
    check_cancel: Callable[[], None],
) -> Iterator[tuple[Polygon, int, int, float]]:
    groups: dict[tuple[int, bytes], list[_Landing]] = defaultdict(list)
    for e in tips:
        check_cancel()
        width = e.length
        mid_x, mid_y = e.point(width / 2, 0)

        def window(a, b, c, d, e=e, width=width):
            return Polygon([e.point((t + 0.5) * width, n * width) for t, n in ((a, b), (c, b), (c, d), (a, d))])

        context = window(-1.3, -1.4, 1.3, 1.3)
        x = mid_x + width * (_T * e.ux + _N * e.nx)
        y = mid_y + width * (_T * e.uy + _N * e.ny)
        pad = _mask(pads, context, x, y)
        # A distinct opposing pad must cover the last part of the track.
        if not pad[3, 4] or pad.all():
            continue
        metal = _mask(tracks, context, x, y)
        if not metal[3, 4] or metal[4, 4]:
            continue
        masks = np.stack((metal, pad))
        forward, reflected = masks.tobytes(), masks[:, :, ::-1].tobytes()
        landing = _Landing(e, 1 if forward <= reflected else -1, None, None, False)
        zone = window(-0.51, -1.26, 0.51, 0.01)
        hits = list(vias.nearby(zone))
        landing.occupied = bool(hits)
        if len(hits) == 1:
            key, via = hits[0]
            if zone.covers(via) and coverage(via) >= 1 - 1e-7:
                donor = landing.transform(via, to_world=False)
                # If both mirror assignments fit equally well, only transfer
                # a footprint invariant under that reflection.
                mirror = scale(donor, -1, 1, origin=(0, 0))
                if forward != reflected or donor.symmetric_difference(mirror).area <= 0.15 * donor.area:
                    landing.donor_id, landing.footprint = key, donor
        signature = (round(math.log(width) / 0.1), min(forward, reflected))
        groups[signature].append(landing)

    for landings in groups.values():
        check_cancel()
        donors = {v.donor_id: v.footprint for v in landings if v.footprint is not None}
        if len(donors) < 3 or len(donors) < 0.75 * len(landings):
            continue
        template = next(iter(donors.values()))
        if any(template.intersection(p).area < 0.70 * template.union(p).area for p in donors.values()):
            continue
        for landing in landings:
            if landing.occupied:
                continue
            check_cancel()
            patch = landing.transform(template, to_world=True)
            if coverage(patch) >= 1 - 1e-7:
                yield patch, len(donors), len(landings), landing.edge.length
