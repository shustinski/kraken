"""On-demand connectivity of aligned conductor outlines and explicit via layers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shapely import Polygon
from shapely.geometry.base import BaseGeometry

from contour._native import backend
from contour._native.backend import TraceCursor

if TYPE_CHECKING:
    from contour.topology_detectors import TopologyFinding
    from contour.topology_evidence import ReferenceDifference

type TraceKey = tuple[str, str, int]  # layer, source frame, polygon id


@dataclass(frozen=True, slots=True)
class TraceObject:
    key: TraceKey
    geometry: Polygon
    is_via: bool = False


@dataclass(frozen=True, slots=True)
class TraceResult:
    """Cumulative observations. Completion covers only the supplied layout."""

    keys: frozenset[TraceKey]
    complete: bool
    cancelled: bool


class TraceIndex:
    def __init__(
        self,
        objects: Iterable[TraceObject],
        *,
        via_layers: Mapping[str, tuple[str, str]] | None = None,
    ) -> None:
        backend.trace_index_init(self, objects, dict(via_layers or {}))

    @property
    def objects(self) -> Mapping[TraceKey, TraceObject]:
        return backend.trace_index_objects(self)

    def _lookup(self, key: TraceKey) -> TraceObject | None:
        return backend.trace_index_lookup(self, key)

    def _candidates(self, layer: str, bounds: BaseGeometry) -> Iterator[TraceObject]:
        return backend.trace_index_candidates(self, layer, bounds)

    def query(self, layer: str, geometry: BaseGeometry, distance: float = 0) -> tuple[TraceObject, ...]:
        from contour._native import backend

        return backend.trace_query(self, layer, geometry, distance)

    def with_patch(self, *, removed: Iterable[TraceKey] = (), added: Iterable[TraceObject] = ()) -> TraceIndex:
        return backend.trace_index_patch(self, removed, added)

    def _adjacent_candidates(self, obj: TraceObject) -> Iterator[TraceObject]:
        return backend.trace_index_adjacent(self, obj)

    def start(self, seed: TraceKey) -> TraceSession:
        obj = self._lookup(seed)
        if obj is None:
            raise KeyError(seed)
        return TraceSession(self, obj)


class TraceSession:
    """A breadth-first traversal with the spatial-query cursor retained across pauses."""

    def __init__(self, index: TraceIndex, seed: TraceObject) -> None:
        self._cursor = TraceCursor(index, seed)

    def advance(self, limit: int | None = None, cancelled: Callable[[], bool] | None = None) -> TraceResult:
        """Stop at a cumulative limit, or grant another 1,000 objects when omitted."""
        keys, complete, stopped = self._cursor.advance(limit, cancelled)
        return TraceResult(frozenset(keys), complete=complete, cancelled=stopped)


def preview_change(
    index: TraceIndex,
    frame: str,
    finding: TopologyFinding | ReferenceDifference,
    limit: int = 1000,
    cancelled: Callable[[], bool] | None = None,
) -> str:
    from contour._native import backend

    return backend.preview_change(index, frame, finding, limit, cancelled)
