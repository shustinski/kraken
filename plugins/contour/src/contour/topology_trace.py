"""On-demand connectivity of aligned conductor outlines and explicit via layers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from shapely import Polygon, STRtree
from shapely.geometry.base import BaseGeometry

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
        self.via_layers = MappingProxyType(dict(via_layers or {}))
        self._vias_by_metal: dict[str, list[str]] = defaultdict(list)
        for via, (lower, upper) in self.via_layers.items():
            if lower == upper or lower in self.via_layers or upper in self.via_layers:
                raise ValueError(f"Via layer {via!r} must connect two different metal layers")
            self._vias_by_metal[lower].append(via)
            self._vias_by_metal[upper].append(via)
        self._base: TraceIndex | None = None
        self._removed: frozenset[TraceKey] = frozenset()
        self._local: dict[TraceKey, TraceObject] = {}
        self._layers: dict[str, list[TraceObject]] = defaultdict(list)
        for obj in objects:
            if obj.key in self._local:
                raise ValueError(f"Duplicate trace object {obj.key!r}")
            if not isinstance(obj.geometry, Polygon) or obj.geometry.is_empty or not obj.geometry.is_valid:
                raise ValueError(f"Trace object {obj.key!r} requires one valid, nonempty polygon")
            self._local[obj.key] = obj
            self._layers[obj.key[0]].append(obj)
        self._trees = {layer: STRtree([obj.geometry for obj in items]) for layer, items in self._layers.items()}

    @property
    def objects(self) -> Mapping[TraceKey, TraceObject]:
        if self._base is None:
            return MappingProxyType(self._local)
        combined = dict(self._base.objects)
        for key in self._removed:
            del combined[key]
        combined.update(self._local)
        return MappingProxyType(combined)

    def _lookup(self, key: TraceKey) -> TraceObject | None:
        obj = self._local.get(key)
        if obj is None and self._base is not None and key not in self._removed:
            return self._base._lookup(key)
        return obj

    def _candidates(self, layer: str, bounds: BaseGeometry) -> Iterator[TraceObject]:
        if self._base is not None:
            for obj in self._base._candidates(layer, bounds):
                if obj.key not in self._removed:
                    yield obj
        tree = self._trees.get(layer)
        if tree is not None:
            objects = self._layers[layer]
            for index in tree.query(bounds):
                yield objects[index]

    def query(self, layer: str, geometry: BaseGeometry, distance: float = 0) -> tuple[TraceObject, ...]:
        from contour._native import backend

        return backend.trace_query(self, layer, geometry, distance)

    def with_patch(self, *, removed: Iterable[TraceKey] = (), added: Iterable[TraceObject] = ()) -> TraceIndex:
        """Overlay local additions/deletions without rebuilding the source's spatial indexes."""
        removed_keys = frozenset(removed)
        for key in removed_keys:
            if self._lookup(key) is None:
                raise KeyError(key)
        overlay = TraceIndex(added, via_layers=self.via_layers)
        for key in overlay._local:
            if key not in removed_keys and self._lookup(key) is not None:
                raise ValueError(f"Adding {key!r} would overwrite an existing trace object")
        overlay._base = self
        overlay._removed = removed_keys
        return overlay

    def _adjacent_candidates(self, obj: TraceObject) -> Iterator[TraceObject]:
        layer = obj.key[0]
        if layer in self.via_layers:
            layers = self.via_layers[layer]
        elif obj.is_via:
            return  # An unassigned via provides no known electrical connection.
        else:
            layers = (layer, *self._vias_by_metal.get(layer, ()))
        for neighbor_layer in layers:
            yield from self._candidates(neighbor_layer, obj.geometry)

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
