"""On-demand connectivity of aligned conductor outlines and explicit via layers."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import count
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING

from shapely import Polygon, STRtree, box
from shapely.geometry.base import BaseGeometry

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
        """Find objects intersecting a shape, optionally within a given distance."""
        if not isfinite(distance) or distance < 0:
            raise ValueError("Query distance must be finite and nonnegative")
        if geometry.is_empty:
            return ()
        if distance == 0:
            return tuple(obj for obj in self._candidates(layer, geometry) if geometry.intersects(obj.geometry))
        left, top, right, bottom = geometry.bounds
        bounds = box(left - distance, top - distance, right + distance, bottom + distance)
        return tuple(obj for obj in self._candidates(layer, bounds) if geometry.dwithin(obj.geometry, distance))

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
        self._index = index
        self._pending: TraceObject | None = seed
        self._queue: deque[TraceObject] = deque()
        self._seen: set[TraceKey] = set()
        self._current = seed
        self._candidates: Iterator[TraceObject] = iter(())
        self._complete = False

    def advance(self, limit: int | None = None, cancelled: Callable[[], bool] | None = None) -> TraceResult:
        """Stop at a cumulative limit, or grant another 1,000 objects when omitted."""
        target = len(self._seen) + 1000 if limit is None else limit
        if target <= 0:
            raise ValueError("Trace limit must be positive")
        while not self._complete:
            if cancelled is not None and cancelled():
                return TraceResult(frozenset(self._seen), complete=False, cancelled=True)
            if self._pending is not None:
                if len(self._seen) >= target:
                    break
                self._seen.add(self._pending.key)
                self._queue.append(self._pending)
                self._pending = None
            candidate = next(self._candidates, None)
            if candidate is None:
                if not self._queue:
                    self._complete = True
                    break
                self._current = self._queue.popleft()
                self._candidates = self._index._adjacent_candidates(self._current)
                continue
            if candidate.key in self._seen:
                continue
            layer = candidate.key[0]
            if candidate.is_via and layer not in self._index.via_layers:
                continue
            if layer == self._current.key[0]:
                connected = candidate.geometry.intersects(self._current.geometry)
            else:
                # A via must land on material. Edge-only contact has zero area.
                connected = candidate.geometry.relate_pattern(self._current.geometry, "T********")
            if connected:
                self._pending = candidate
        return TraceResult(frozenset(self._seen), complete=self._complete, cancelled=False)


def preview_change(
    index: TraceIndex,
    frame: str,
    finding: TopologyFinding | ReferenceDifference,
    limit: int = 1000,
    cancelled: Callable[[], bool] | None = None,
) -> str:
    """Compare the same local terminals before/after a hypothetical edit."""
    layer, kind, patch = finding.layer, finding.kind, finding.patch
    via = kind.endswith("_via")
    if via and layer not in index.via_layers:
        return "Не задана пара слоёв перехода для проверки достижимости"
    originals = [index.objects[layer, frame, identifier] for identifier in finding.polygon_ids]
    removed: set[TraceKey] = set()
    added: list[TraceObject] = []
    terminals: list[tuple[TraceKey, TraceKey]] = []
    serial = count(-1, -1)

    def fresh_key() -> TraceKey:
        while True:
            key = (layer, frame, next(serial))
            if index._lookup(key) is None:
                return key

    if via:
        footprints = [patch, *(obj.geometry for obj in originals)]
        for metal in index.via_layers[layer]:
            contacts = {
                obj.key
                for footprint in footprints
                for obj in index.query(metal, footprint)
                if obj.geometry.relate_pattern(footprint, "T********")
            }
            terminals.extend((key, key) for key in sorted(contacts))
    if kind in {"missing_via", "shifted_via", "missing_metal", "collinear_gap", "t_gap"}:
        if kind == "shifted_via":
            if len(originals) != 1:
                raise ValueError("A shifted via must identify exactly one original contact")
            removed.add(originals[0].key)
            added.append(TraceObject(originals[0].key, patch, is_via=True))
        else:
            added.append(TraceObject(fresh_key(), patch, is_via=via))
        if not via:
            terminals.extend((obj.key, obj.key) for obj in sorted(index.query(layer, patch), key=lambda obj: obj.key))
    elif kind in {"extra_metal", "extra_via", "narrow_bridge", "point_touch"}:
        for obj in originals:
            remaining = obj.geometry.difference(patch)
            if remaining.equals(obj.geometry):
                continue
            removed.add(obj.key)
            pieces = (remaining,) if isinstance(remaining, Polygon) else remaining.geoms
            for geom in pieces:
                if not isinstance(geom, Polygon) or geom.is_empty:
                    continue
                piece = TraceObject(fresh_key(), geom, is_via=via)
                added.append(piece)
                if not via:
                    terminals.append((obj.key, piece.key))
        if not via and len(terminals) < 2:
            neighbors = {
                other.key
                for obj in originals
                for other in index._adjacent_candidates(obj)
                if other.key not in removed and other.geometry.intersects(obj.geometry)
            }
            terminals.extend((key, key) for key in sorted(neighbors))
    else:
        raise ValueError(f"Unknown topology edit {kind!r}")

    if len(terminals) < 2:
        return "Недостаточно локальных контактов для сравнения достижимости"
    preview = index.with_patch(removed=removed, added=added)
    before_seed, after_seed = terminals[0]
    before = index.start(before_seed).advance(limit, cancelled)
    after = preview.start(after_seed).advance(limit, cancelled)
    if before.cancelled or after.cancelled:
        return "Сравнение остановлено"
    previous = {i for i, (key, _) in enumerate(terminals) if key in before.keys}
    current = {i for i, (_, key) in enumerate(terminals) if key in after.keys}
    message = f"Достижимые контакты в загруженной области: {len(previous)} → {len(current)} из {len(terminals)}"
    if not (before.complete and after.complete):
        return message + " · достигнут лимит, показаны только посещённые контакты"
    return message + f" (+{len(current - previous)} / −{len(previous - current)})"
