"""Local vector evidence for reviewable wiring hypotheses, in layout coordinates."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass

from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from contour._native import backend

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
    yield from backend.topology_parts(shape)


_Layer = backend.TopologyLayer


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
        return backend.edge_point(self, along, outward)

    def project(self, point: XY) -> XY:
        return backend.edge_project(self, point)


def _edges(key: int, polygon: Polygon) -> Iterator[_Edge]:
    # Remove collinear vertices inserted by vectorization before measuring a trace end.
    yield from backend.topology_edges(key, polygon)


def _gap(layer: str, tip: _Edge, facing: _Edge, max_gap: float) -> TopologyFinding | None:
    return backend.topology_gap(layer, tip, facing, max_gap)


def _bridges(layer: str, key: int, shape: Polygon, width: float) -> Iterator[TopologyFinding]:
    # A neck is significant only when removing it separates two substantial cores.
    yield from backend.topology_bridges(layer, key, shape, width)


def _separate_bridge(layer, key, part, width, neighbours):
    # A thin bar can be a third CIF primitive laid across two existing rails.
    # Restrict booleans to its immediate surroundings on these conductors.
    yield from backend.topology_separate_bridge(layer, key, part, width, neighbours)


def _wire_findings(
    layer: str,
    metal: _Layer,
    max_gap: float,
    width: float,
    cancelled: Callable[[], bool],
    terminal_edges: list[_Edge] | None = None,
) -> Iterator[TopologyFinding]:
    yield from backend.topology_wires(layer, metal, max_gap, width, cancelled, terminal_edges)


def _via_rows(centres: dict[int, XY], axis: int, tolerance: float) -> Iterator[list[int]]:
    yield from backend.topology_rows(centres, axis, tolerance)


def _surplus_sites(row: list[int], projected: dict[int, XY], axis: int) -> Iterator[tuple[int, float]]:
    yield from backend.topology_surplus(row, projected, axis)


def _array_sites(
    row: list[int], centres: dict[int, XY], projected: dict[int, XY], axis: int
) -> Iterator[tuple[XY, float, int, int]]:
    # Bracketed sites only. Two regular adjacent pitches give stronger evidence than one.
    yield from backend.topology_array_sites(row, centres, projected, axis)


def _coverage(patch: Polygon, layers: list[_Layer]) -> float:
    return backend.topology_coverage(patch, layers)


def _array_coordinates(centres: dict[int, XY], tree: STRtree) -> dict[int, XY]:
    # Infer a common pair of row/column axes from actual nearest-contact displacements.
    return backend.topology_array_coordinates(centres, tree)


def _via_findings(
    layer_name: str,
    vias: Mapping[int, Polygon],
    layers: list[_Layer],
    known_stack: bool,
    max_gap: float,
    cancelled: Callable[[], bool],
) -> Iterator[TopologyFinding]:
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
    return backend.detect_topology(metal_layers, dict(vias), via_layers, via_layer, max_gap, bridge_width, cancelled)
