"""Local vector evidence for reviewable wiring hypotheses, in layout coordinates."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass

from shapely import STRtree, union_all
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

type XY = tuple[float, float]
type Metal = Polygon | MultiPolygon


@dataclass(frozen=True, slots=True)
class TopologyFinding:
    kind: str
    layer: str
    xy: XY
    polygon_ids: tuple[int, ...]
    score: float
    evidence: dict[str, float]
    patch: Polygon
    old_xy: XY | None = None


def _check_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise CancelledError


def _parts(shape: BaseGeometry) -> Iterator[Polygon]:
    from contour._native import backend

    yield from backend.topology_parts(shape)


class _Layer:
    def __init__(self, shapes: Mapping[int, Metal]):
        self.ids = tuple(shapes)
        self.shapes = tuple(shapes.values())
        self.tree = STRtree(self.shapes)

    def nearby(self, footprint: BaseGeometry, distance: float = 0.0) -> Iterator[tuple[int, Metal]]:
        for index in self.tree.query(footprint, predicate="dwithin", distance=distance):
            yield self.ids[index], self.shapes[index]

    def local_metal(self, footprint: BaseGeometry, distance: float = 0.0) -> BaseGeometry:
        return union_all([shape for _, shape in self.nearby(footprint, distance)])


@dataclass(frozen=True, slots=True)
class _Edge:
    polygon_id: int
    start: XY
    end: XY
    ux: float
    uy: float
    nx: float
    ny: float
    length: float
    is_end: bool

    def point(self, along: float, outward: float) -> XY:
        return (
            self.start[0] + self.ux * along + self.nx * outward,
            self.start[1] + self.uy * along + self.ny * outward,
        )

    def project(self, point: XY) -> XY:
        dx, dy = point[0] - self.start[0], point[1] - self.start[1]
        return dx * self.ux + dy * self.uy, dx * self.nx + dy * self.ny


def _edges(key: int, polygon: Polygon) -> Iterator[_Edge]:
    # Remove collinear vertices inserted by vectorization before measuring a trace end.
    from contour._native import backend

    yield from backend.topology_edges(key, polygon)


def _gap(layer: str, tip: _Edge, facing: _Edge, max_gap: float) -> TopologyFinding | None:
    from contour._native import backend

    return backend.topology_gap(layer, tip, facing, max_gap)


def _bridges(layer: str, key: int, shape: Polygon, width: float) -> Iterator[TopologyFinding]:
    # A neck is significant only when removing it separates two substantial cores.
    from contour._native import backend

    yield from backend.topology_bridges(layer, key, shape, width)


def _separate_bridge(layer, key, part, width, neighbours):
    # A thin bar can be a third CIF primitive laid across two existing rails.
    # Restrict booleans to its immediate surroundings on these conductors.
    from contour._native import backend

    yield from backend.topology_separate_bridge(layer, key, part, width, neighbours)


def _wire_findings(
    layer: str,
    metal: _Layer,
    max_gap: float,
    width: float,
    cancelled: Callable[[], bool],
    terminal_edges: list[_Edge] | None = None,
) -> Iterator[TopologyFinding]:
    from contour._native import backend

    yield from backend.topology_wires(layer, metal, max_gap, width, cancelled, terminal_edges)


def _via_rows(centres: dict[int, XY], axis: int, tolerance: float) -> Iterator[list[int]]:
    from contour._native import backend

    yield from backend.topology_rows(centres, axis, tolerance)


def _surplus_sites(row: list[int], projected: dict[int, XY], axis: int) -> Iterator[tuple[int, float]]:
    from contour._native import backend

    yield from backend.topology_surplus(row, projected, axis)


def _array_sites(
    row: list[int], centres: dict[int, XY], projected: dict[int, XY], axis: int
) -> Iterator[tuple[XY, float, int, int]]:
    # Bracketed sites only. Two regular adjacent pitches give stronger evidence than one.
    from contour._native import backend

    yield from backend.topology_array_sites(row, centres, projected, axis)


def _coverage(patch: Polygon, layers: list[_Layer]) -> float:
    from contour._native import backend

    return backend.topology_coverage(patch, layers)


def _array_coordinates(centres: dict[int, XY], tree: STRtree) -> dict[int, XY]:
    # Infer a common pair of row/column axes from actual nearest-contact displacements.
    from contour._native import backend

    return backend.topology_array_coordinates(centres, tree)


def _via_findings(
    layer_name: str,
    vias: Mapping[int, Polygon],
    layers: list[_Layer],
    known_stack: bool,
    max_gap: float,
    cancelled: Callable[[], bool],
) -> Iterator[TopologyFinding]:
    from contour._native import backend

    yield from backend.topology_vias(layer_name, dict(vias), layers, known_stack, max_gap, cancelled)


def detect_topology(
    metal_layers: Mapping[str, Mapping[int, Metal]],
    vias: Mapping[int, Polygon],
    *,
    via_layers: tuple[str, str] | None = None,
    via_layer: str = "via",
    max_gap: float = 4.0,
    bridge_width: float = 3.0,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[TopologyFinding]:
    from contour._native import backend

    return backend.detect_topology(metal_layers, dict(vias), via_layers, via_layer, max_gap, bridge_width, cancelled)
