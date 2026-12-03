"""Errors grouped by dirty zones: the «By dirt zones» tree of the error list and the dirt report
(``<frame>.dirt.json`` with the errors of every zone). Qt-free; works on finished results only.

An error lies in a zone when its outline (its box when it has none) shares a pixel with the zone
(holes excluded). An error in several zones goes to the dirtiest of them. Pair findings may lie in
a zone of either layer of the pair, so every zone keeps the layer it was found on.

Zone weight = dirtiness (0..1) x zone area in cells (``area_px / (pitch_x * pitch_y)``): a big
mildly dirty zone and a small very dirty one can be compared by it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from .dirt_error_link import _cell_bbox, _cell_intersects_region, _cell_outline_points
from .dirt_geometry import region_contours, region_holes
from .dirt_regions import DIRT_VERSION, LEVELS, DirtConfig, DirtRegion, FrameDirtResult

REPORT_FORMAT = "karakal.dirt_report.v1"
_LEVEL_RANK = {level: index for index, level in enumerate(LEVELS)}


class ErrorEntry(NamedTuple):
    """One error of the list, as the dirt tree and the dirt report read it. A named tuple: a run
    has hundreds of thousands of them and the tree is rebuilt whenever a filter changes."""

    record_key: str
    cell_index: int
    error_type: str
    status: str
    score: float
    bbox: tuple[int, int, int, int]
    reasons: tuple[str, ...] = ()
    outline: tuple = ()
    row: int = -1
    col: int = -1
    # Layer the error belongs to (model id, or the pair key for pair findings).
    layer: str = ""
    # 0: the shown layer's own list, 1: findings of the pairs the layer is in.
    source: int = 0
    # Dirt level the error list gave it against the same zones ("" = in no zone, None = not known):
    # an error in no zone skips the pixel test.
    dirt_level: str | None = None

    @property
    def finding_id(self) -> str:
        return f"{self.layer}:{self.record_key}:{self.source}:{self.cell_index}"


@dataclass(frozen=True, slots=True)
class ZoneRef:
    layer: str
    region: DirtRegion
    weight: float


@dataclass(frozen=True, slots=True)
class ZoneNode:
    zone: ZoneRef
    errors: tuple[ErrorEntry, ...]


@dataclass(frozen=True, slots=True)
class FrameNode:
    record_key: str
    record_name: str
    zones: tuple[ZoneNode, ...]
    outside: tuple[ErrorEntry, ...]
    # False: dirt was not looked for in this frame (all its errors are «outside»).
    dirt_known: bool
    max_dirtiness: float

    @property
    def error_count(self) -> int:
        return len(self.outside) + sum(len(node.errors) for node in self.zones)


@dataclass(frozen=True, slots=True)
class LayerNode:
    layer: str
    title: str
    frames: tuple[FrameNode, ...]

    @property
    def error_count(self) -> int:
        return sum(frame.error_count for frame in self.frames)


@dataclass(frozen=True, slots=True)
class FrameErrorsInput:
    record_key: str
    record_name: str
    errors: tuple[ErrorEntry, ...]
    # Dirt of every layer the frame's errors may lie in (None: not looked for on that layer).
    dirt_by_layer: Mapping[str, FrameDirtResult | None]


def result_pitch(result: FrameDirtResult | None) -> tuple[float, float]:
    """Cell pitch the frame's dirt was found with (the default one for results that do not say)."""

    defaults = DirtConfig()
    pitch = (getattr(result, "settings", None) or {}).get("pitch_px") if result is not None else None
    try:
        px, py = float(pitch[0]), float(pitch[1])
        if px > 0 and py > 0:
            return px, py
    except (TypeError, ValueError, IndexError):
        pass
    return float(defaults.pitch_x), float(defaults.pitch_y)


def region_weight(region: DirtRegion, pitch: tuple[float, float] | None = None) -> float:
    px, py = pitch or (DirtConfig().pitch_x, DirtConfig().pitch_y)
    cell_area = max(1e-6, float(px) * float(py))
    return round(float(region.dirtiness) * float(region.area_px) / cell_area, 3)


def zone_refs(dirt_by_layer: Mapping[str, FrameDirtResult | None]) -> tuple[ZoneRef, ...]:
    refs: list[ZoneRef] = []
    for layer, result in dirt_by_layer.items():
        if result is None:
            continue
        pitch = result_pitch(result)
        refs.extend(ZoneRef(str(layer), region, region_weight(region, pitch)) for region in result.regions or ())
    return tuple(refs)


def _zone_rank(zone: ZoneRef) -> tuple:
    return (float(zone.region.dirtiness), _LEVEL_RANK.get(str(zone.region.level), -1), float(zone.weight))


def zone_of_error(error, zones: Sequence[ZoneRef], allowed_layers: Iterable[str] | None = None) -> int:
    """Index of the dirtiest zone the error lies in, -1 when it lies in none. ``allowed_layers``
    limits the zones to those layers.

    ``error.dirt_level`` set by the list against the same zones saves pixel tests: "" means in no
    zone; a level means in one of them, so with every zone allowed the last box candidate left
    needs no test."""

    tagged = getattr(error, "dirt_level", None)
    if not zones or tagged == "":
        return -1
    bbox = _cell_bbox(error)
    if bbox is None:
        return -1
    allowed = None if allowed_layers is None else {str(layer) for layer in allowed_layers}
    bx, by, bw, bh = bbox
    candidates = []
    for index, zone in enumerate(zones):
        if allowed is not None and zone.layer not in allowed:
            continue
        rx, ry, rw, rh = (int(value) for value in zone.region.bbox[:4])
        if bx + bw <= rx or rx + rw <= bx or by + bh <= ry or ry + rh <= by:
            continue
        candidates.append((tuple(-value for value in _zone_rank(zone)), index))
    # Dirtiest first; at an equal rank the earlier zone.
    candidates.sort()
    outline = None
    for position, (_rank, index) in enumerate(candidates):
        if tagged and allowed is None and position == len(candidates) - 1:
            return index
        if outline is None:
            outline = _cell_outline_points(error)
            if outline is None:
                outline = ()
        zone = zones[index]
        if _cell_intersects_region(bx, by, bw, bh, outline if len(outline) else None, zone.region):
            return index
    return -1


def assign_errors(
    errors: Iterable[ErrorEntry],
    zones: Sequence[ZoneRef],
    source_layers: Mapping[int, Sequence[str]] | None = None,
) -> tuple[dict[int, list[ErrorEntry]], list[ErrorEntry]]:
    """Errors by the index of their zone, and the errors outside every zone. ``source_layers``
    (source -> layers) keeps the errors of a source to the zones of those layers: a layer's own
    errors to its own zones, pair findings to the zones of both layers of the pair."""

    by_zone: dict[int, list[ErrorEntry]] = {}
    outside: list[ErrorEntry] = []
    for error in errors:
        allowed = source_layers.get(int(error.source)) if source_layers else None
        index = zone_of_error(error, zones, allowed)
        if index < 0:
            outside.append(error)
        else:
            by_zone.setdefault(index, []).append(error)
    return by_zone, outside


def _error_order(error: ErrorEntry) -> tuple:
    return (-float(error.score), int(error.cell_index))


def build_frame_node(frame: FrameErrorsInput) -> FrameNode:
    zones = zone_refs(frame.dirt_by_layer)
    dirt_known = any(result is not None for result in frame.dirt_by_layer.values())
    by_zone, outside = assign_errors(frame.errors, zones)
    # Zones without errors are kept too (the tree shows them grey).
    nodes = [
        ZoneNode(zone, tuple(sorted(by_zone.get(index, ()), key=_error_order))) for index, zone in enumerate(zones)
    ]
    # Dirtiest zone first; at equal dirtiness the one with more errors.
    nodes.sort(key=lambda node: (-float(node.zone.region.dirtiness), -len(node.errors), node.zone.layer, node.zone.region.id))
    return FrameNode(
        record_key=str(frame.record_key),
        record_name=str(frame.record_name),
        zones=tuple(nodes),
        outside=tuple(sorted(outside, key=_error_order)),
        dirt_known=dirt_known,
        max_dirtiness=max((float(zone.region.dirtiness) for zone in zones), default=0.0),
    )


def order_frames(frames: Iterable[FrameNode]) -> tuple[FrameNode, ...]:
    """Frames by the dirtiness of their dirtiest zone; frames without zones at the end."""

    return tuple(
        sorted(
            frames,
            key=lambda frame: (
                0 if frame.max_dirtiness > 0 else 1,
                -frame.max_dirtiness,
                -frame.error_count,
                frame.record_name,
            ),
        )
    )


def _has_zones(frame: FrameErrorsInput) -> bool:
    return any(result is not None and result.regions for result in frame.dirt_by_layer.values())


def build_layer_node(
    layer: str, title: str, frames: Iterable[FrameErrorsInput], cancelled: Callable[[], bool] | None = None
) -> LayerNode:
    """Frames with errors, and frames with dirty zones but no error left by the filters."""

    nodes = []
    for position, frame in enumerate(frames):
        if cancelled is not None and position % 256 == 0 and cancelled():
            raise TreeBuildCancelled
        if frame.errors or _has_zones(frame):
            nodes.append(build_frame_node(frame))
    return LayerNode(layer=str(layer), title=str(title), frames=order_frames(nodes))


# The tree from a snapshot of the list (may run off the UI thread) ------------------------------


class TreeBuildCancelled(Exception):
    pass


def error_entries(record_key: str, result, rows: Sequence[tuple], *, layer: str, source: int, filter_key: str) -> tuple:
    """Rows of the error list (``(index, row, col, bbox, score, status, reasons, error_type,
    cluster_id, cluster_label, dirt_level)``) passing the error type filter, as ErrorEntry."""

    cells = tuple(getattr(result, "per_cell_results", getattr(result, "cells", ())) or ())
    record_key, layer, source = str(record_key), str(layer), int(source)
    entries = []
    for row in rows:
        if filter_key != "all" and row[7] != filter_key and filter_key not in row[6]:
            continue
        index, dirt_level = row[0], row[10]
        # The outline is only read for errors the list found in a zone (the others are outside).
        outline = getattr(cells[index], "outline", None) if dirt_level and 0 <= index < len(cells) else None
        entries.append(
            ErrorEntry(
                record_key, index, row[7], row[5], row[4], row[3], row[6],
                outline if outline is not None else (), row[1], row[2], layer, source, dirt_level,
            )
        )
    return tuple(entries)


@dataclass(frozen=True, slots=True)
class TreeSlot:
    """One frame of the error list: its result and list rows (both never changed in place) and its
    dirt on every layer its errors may lie in."""

    source: int
    record_key: str
    record_name: str
    result: object
    rows: tuple
    dirt_by_layer: Mapping[str, FrameDirtResult | None]


@dataclass(frozen=True, slots=True)
class TreeSnapshot:
    """What the tree is built from, taken on the UI thread: later changes of the window do not
    reach it."""

    shown_layer: str
    shown_title: str
    pair_layer: str
    pair_title: str
    filter_key: str
    # False: no dirt was found in the run (frames without errors are then left out).
    dirt_known: bool
    slots: tuple[TreeSlot, ...]

    @property
    def row_count(self) -> int:
        return sum(len(slot.rows) for slot in self.slots)


def tree_inputs(snapshot: TreeSnapshot, cancelled: Callable[[], bool] | None = None) -> dict[int, list[FrameErrorsInput]]:
    """Frames of the snapshot with their filtered errors, by source (0: the shown layer or pair,
    1: findings of the pairs the shown layer is in)."""

    by_source: dict[int, list[FrameErrorsInput]] = {0: [], 1: []}
    for position, slot in enumerate(snapshot.slots):
        if cancelled is not None and position % 256 == 0 and cancelled():
            raise TreeBuildCancelled
        layer = snapshot.pair_layer if slot.source == 1 else snapshot.shown_layer
        entries = error_entries(
            slot.record_key, slot.result, slot.rows, layer=layer, source=slot.source, filter_key=snapshot.filter_key
        )
        # A frame whose errors the filters took all still shows its zones (grey) under the
        # layer; the branch of pair findings keeps to frames with findings.
        if not entries and (slot.source != 0 or not snapshot.dirt_known):
            continue
        by_source.setdefault(int(slot.source), []).append(
            FrameErrorsInput(slot.record_key, slot.record_name, entries, slot.dirt_by_layer)
        )
    return by_source


def build_tree(snapshot: TreeSnapshot, cancelled: Callable[[], bool] | None = None) -> tuple[LayerNode, ...]:
    """Layer nodes of the tree (layers without frames left out). Pure: reads only the snapshot."""

    inputs = tree_inputs(snapshot, cancelled)
    layers = (
        build_layer_node(snapshot.shown_layer, snapshot.shown_title, inputs.get(0, ()), cancelled),
        build_layer_node(snapshot.pair_layer, snapshot.pair_title, inputs.get(1, ()), cancelled),
    )
    return tuple(layer for layer in layers if layer.frames)


# Report ------------------------------------------------------------------------------------------


def error_payload(error: ErrorEntry) -> dict:
    x, y, w, h = (int(value) for value in error.bbox[:4])
    return {
        "id": error.finding_id,
        "type": str(error.error_type),
        "layer": str(error.layer),
        "bbox": {"x": x, "y": y, "w": w, "h": h},
        "score": round(float(error.score), 4),
        "status": str(error.status),
        "reasons": [str(reason) for reason in error.reasons],
    }


def zone_report_payload(zone: ZoneRef, errors: Sequence[ErrorEntry]) -> dict:
    region = zone.region
    x, y, w, h = (int(value) for value in region.bbox[:4])
    return {
        "id": int(region.id),
        "layer": str(zone.layer),
        "level": str(region.level),
        "dirtiness": round(float(region.dirtiness), 3),
        "peak": None if region.peak is None else round(float(region.peak), 3),
        "weight": round(float(zone.weight), 3),
        "area_px": int(region.area_px),
        "bbox": {"x": x, "y": y, "w": w, "h": h},
        "contours": [[[int(px), int(py)] for px, py in ring] for ring in region_contours(region)],
        "holes": [[[int(px), int(py)] for px, py in hole] for hole in region_holes(region)],
        "error_count": len(errors),
        "errors": [error_payload(error) for error in errors],
    }


def frame_report(
    frame_key: str,
    dirt_by_layer: Mapping[str, FrameDirtResult | None],
    errors: Sequence[ErrorEntry] | None,
    source_layers: Mapping[int, Sequence[str]] | None = None,
    filters: Mapping | None = None,
    listed: bool | None = None,
) -> dict:
    """Every zone of a frame with its errors, and the errors outside (``karakal.dirt_report.v1``).

    ``errors`` None: the frame has no cell check result; the lists stay empty. ``filters``: which
    filters chose the errors (None: no errors were given). ``listed`` False: the frame filters of
    the list (excluded frames, percentiles, frame set) leave the frame out, so it has no errors
    here although its cell check found some (None: not known).
    """

    zones = zone_refs(dirt_by_layer)
    by_zone, outside = assign_errors(errors or (), zones, source_layers)
    return {
        "format": REPORT_FORMAT,
        "dirt_version": DIRT_VERSION,
        "frame": str(frame_key),
        "errors_known": errors is not None,
        "filters": dict(filters) if filters is not None else None,
        "listed": None if listed is None else bool(listed),
        "zones": [
            zone_report_payload(zone, sorted(by_zone.get(index, ()), key=_error_order)) for index, zone in enumerate(zones)
        ],
        "outside": [error_payload(error) for error in sorted(outside, key=_error_order)],
    }
