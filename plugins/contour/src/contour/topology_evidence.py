"""Compare a disputed site with registered observations and repeated cell geometry.

All vectors are in the editor's coordinate system. A registered layer present
with zero shapes is observed empty. An omitted layer supplies no observation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from shapely import Geometry, LineString, Polygon, STRtree

type Layers = Mapping[str, Mapping[int, Polygon]]
type XY = tuple[float, float]
type PatternGroup = tuple[Polygon, dict[str, Geometry], list[tuple[str, tuple[float, float, float, float]]]]


@dataclass(frozen=True)
class GeometryObservation:
    name: str
    layers: Layers
    coverage: Polygon


@dataclass(frozen=True)
class CellInstance:
    template: str
    instance: str
    bounds: Polygon
    orientation: str | None = None


@dataclass(frozen=True)
class FunctionPin:
    instance: str
    name: str
    role: Literal["input", "output", "inout", "power", "ground", "unknown"]
    layer: str
    xy: XY


@dataclass(frozen=True)
class MaskObservation:
    name: str
    layer: str
    foreground: np.ndarray
    origin: XY = (0, 0)
    valid: np.ndarray | None = None

    def __post_init__(self):
        if self.foreground.ndim != 2 or self.foreground.dtype != np.bool_:
            raise ValueError("foreground must be a two-dimensional boolean mask")
        if self.valid is not None and (self.valid.shape != self.foreground.shape or self.valid.dtype != np.bool_):
            raise ValueError("validity must be a boolean mask on the foreground grid")

    def occupancy(self, patch: Polygon) -> float | None:
        from contour._native import backend

        return backend.mask_occupancy(self, patch)


@dataclass(frozen=True)
class ReferenceDifference:
    kind: str
    layer: str
    patch: Polygon
    polygon_ids: tuple[int, ...]
    context_iou: float | None = None
    instance: str | None = None

    @property
    def xy(self) -> XY:
        point = self.patch.representative_point()
        return (point.x, point.y)


class _IndexedLayers:
    def __init__(self, layers: Layers):
        self.layers = layers
        self.ids = {layer: tuple(shapes) for layer, shapes in layers.items()}
        self.trees = {layer: STRtree(list(shapes.values())) for layer, shapes in layers.items()}

    def hits(self, layer: str, clip: Geometry) -> tuple[int, ...]:
        from contour._native import backend

        return backend.indexed_hits(self, layer, clip)

    def crop(self, layer: str, clip: Geometry) -> Geometry:
        from contour._native import backend

        return backend.indexed_crop(self, layer, clip)


def _parts(shape: Geometry) -> Iterable[Polygon]:
    from contour._native import backend

    yield from backend.topology_parts(shape)


_WANTS_PRESENT = {"collinear_gap", "t_gap", "missing_metal", "missing_via", "shifted_via"}
_WANTS_ABSENT = {"extra_metal", "narrow_bridge", "point_touch", "extra_via"}


def _context_iou(current: Mapping[str, Geometry], other: Mapping[str, Geometry], mask: Polygon | None) -> float | None:
    from contour._native import backend

    return backend.context_iou(current, other, mask)


def _match(name, source_type, fill, context_iou, wants_present, orientation=None):
    from contour._native import backend

    return backend.evidence_match(name, source_type, fill, context_iou, wants_present, orientation)


class TopologyEvidence:
    def __init__(
        self,
        layers: Layers,
        *,
        via_layer: str = "via",
        references: Sequence[GeometryObservation] = (),
        observations: Sequence[GeometryObservation | MaskObservation] = (),
        cells: Sequence[CellInstance] = (),
        pins: Sequence[FunctionPin] = (),
        context_radius: float = 12.0,
    ):
        if not isfinite(context_radius) or context_radius <= 0:
            raise ValueError("context radius must be positive and finite")
        names = [s.name for s in (*references, *observations)]
        if len(set(names)) != len(names):
            raise ValueError("each observation needs a distinct source name")
        if len({c.instance for c in cells}) != len(cells):
            raise ValueError("cell instance names must be distinct")
        self._data = _IndexedLayers(layers)
        self._via_layer = via_layer
        self._vectors = [(s, _IndexedLayers(s.layers), "reference") for s in references]
        self._vectors.extend(
            (s, _IndexedLayers(s.layers), "frame") for s in observations if isinstance(s, GeometryObservation)
        )
        self._masks = [s for s in observations if isinstance(s, MaskObservation)]
        self._cells = tuple(cells)
        self._cell_tree = STRtree([c.bounds for c in cells])
        self._pattern_groups: dict[str, tuple[PatternGroup, ...]] = {}
        self._pins = tuple(pins)
        self._radius = context_radius

    def reference_differences(
        self, *, cancelled: Callable[[], bool] | None = None, exemplar_layers: Layers | None = None
    ) -> Iterable[ReferenceDifference]:
        from contour._native import backend

        yield from backend.reference_differences_iter(self, cancelled, exemplar_layers)

    def peer_differences(
        self, *, cancelled: Callable[[], bool] | None = None, exemplar_layers: Layers | None = None
    ) -> Iterable[ReferenceDifference]:
        from contour._native import backend

        yield from backend.peer_differences_iter(self, cancelled, exemplar_layers)

    def assess(self, kind: str, layer: str, patch: Polygon, *, cancelled: Callable[[], bool] | None = None) -> dict:
        from contour._native import backend

        return backend.evidence_assess(self, kind, layer, patch, cancelled)

    def _groups(self, template, cancelled):
        from contour._native import backend

        return backend.evidence_groups(self, template, cancelled)

    def _cell_matches(self, layer, patch, wants_present, window, cancelled):
        from contour._native import backend

        yield from backend.cell_matches(self, layer, patch, wants_present, window, cancelled)


def _rotations():
    from contour._native import backend

    yield from backend.evidence_rotations()


def _orientations(source: Polygon, target: Polygon):
    from contour._native import backend

    yield from backend.orientations(source, target)


def _check_cancelled(cancelled: Callable[[], bool] | None):
    if cancelled and cancelled():
        raise CancelledError


def _anchor_key(layer: str, shape: Geometry):
    from contour._native import backend

    return backend.evidence_anchor_key(layer, shape)


def find_cell_instances(
    layers: Layers,
    exemplar: CellInstance,
    *,
    limit: int | None = 100,
    cancelled: Callable[[], bool] | None = None,
    exemplar_layers: Layers | None = None,
    covered: Callable[[Polygon], bool] | None = None,
) -> list[CellInstance]:
    from contour._native import backend

    return backend.find_cell_instances(layers, exemplar, limit, cancelled, exemplar_layers, covered)


def transfer_pins(exemplar: CellInstance, peer: CellInstance, pins: Iterable[FunctionPin]) -> tuple[FunctionPin, ...]:
    from contour._native import backend

    return backend.transfer_pins(exemplar, peer, pins)


@dataclass(frozen=True)
class ShiftObservation:
    expected_xy: XY
    observed_xy: XY

    @property
    def offset(self) -> XY:
        return self.observed_xy[0] - self.expected_xy[0], self.observed_xy[1] - self.expected_xy[1]


def systematic_seam_offsets(
    shifts: Iterable[ShiftObservation],
    seams: Mapping[str, LineString],
    *,
    distance: float,
    tolerance: float,
) -> list[dict]:
    from contour._native import backend

    return backend.seam_offsets(shifts, seams, distance, tolerance)
