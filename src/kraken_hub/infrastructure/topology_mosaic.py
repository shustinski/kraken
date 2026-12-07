"""Read a pinned vector exchange and inspect its registered geometry in spatial windows."""

from __future__ import annotations

import json
from array import array
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from kraken_manager.infrastructure.stitching import StitchCancelled
from kraken_manager.domain.stitch_plan import LayerStitchRevision
from kraken_manager.infrastructure.mosaic import MosaicReader, fingerprint
from kraken_manager.infrastructure.vector_exchange import (
    MAX_LINE,
    VectorExchangeReader,
    decode_coverage,
    exchange_block,
)
from shapely import STRtree, Point, Polygon, box, get_parts, intersects_xy, union_all
from shapely.geometry import shape

from contour.topology_detectors import TopologyFinding, detect_topology
from contour.topology_trace import TraceIndex, TraceObject, preview_change
from kraken_hub.infrastructure.topology_seams import register_frame, repeated_offsets
from kraken_hub.application.remote_error import RemoteServerError
from kraken_manager.application.errors import ApplicationError

type Cancel = Callable[[], bool]


def _check(cancelled: Cancel) -> None:
    if cancelled():
        raise StitchCancelled("Проверка слоя остановлена")


def _start_at(index: TraceIndex, xy: tuple[float, float]):
    for obj in index.query("conductor", Point(xy)):
        return index, index.start(obj.key)
    raise ValueError("В выбранной точке нет проводника")


def _trace_blocks(metadata, read, column, row, xy, cancelled):
    """Fetch at most the clicked block and its eight immediate neighbors."""
    render = metadata["render"]
    step = render["block_size"]
    columns = ceil(render["width"] / step)
    rows = ceil(render["height"] / step)
    pieces = []
    for r in range(max(row - 1, 0), min(row + 2, rows)):
        for c in range(max(column - 1, 0), min(column + 2, columns)):
            _check(cancelled)
            pieces.extend(shape(f["geometry"]) for f in read(c, r)["features"] if f["category"] == "conductor")
    index = TraceIndex(TraceObject(("conductor", "", i), poly) for i, poly in enumerate(get_parts(union_all(pieces))))
    return _start_at(index, xy)


def _match_display(metadata, header):
    if any(header[key] != metadata[key] for key in ("job_id", "plan_sha256", "render")):
        raise ValueError("Версия векторов отличается от показанной мозаики")


def trace_local_block(path, metadata, column, row, xy, cancelled):
    with MosaicReader(path) as reader:
        _match_display(metadata, reader.metadata)
        render = metadata["render"]
        left, top, *_ = render["bounds"]
        step = render["block_size"]
        return _trace_blocks(
            metadata, lambda c, r: reader.read_vectors(left + c * step, top + r * step), column, row, xy, cancelled
        )


def trace_registered_block(load_header, load_block, metadata, column, row, xy, cancelled):
    header = load_header()
    _match_display(metadata, header)
    return _trace_blocks(
        metadata, lambda c, r: exchange_block(header, c, r, load_block(c, r)), column, row, xy, cancelled
    )


@dataclass(frozen=True, slots=True)
class MosaicSite:
    column: int
    row: int
    finding: TopologyFinding
    conflicting_frames: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MosaicPage:
    column: int
    row: int
    findings: tuple[MosaicSite, ...]


@dataclass
class _Block:
    x: int
    y: int
    width: int
    height: int
    features: list
    conflicts: list
    coverage: np.ndarray | None

    def has_unknown(self, patch: Polygon) -> bool:
        """Check the patch's sampled pixels, including subpixel sites by nearest centre."""
        left, top, right, bottom = patch.bounds
        x1, y1 = max(self.x, floor(left + 0.5)), max(self.y, floor(top + 0.5))
        x2, y2 = min(self.x + self.width, floor(right + 0.5) + 1), min(self.y + self.height, floor(bottom + 0.5) + 1)
        if x1 >= x2 or y1 >= y2:
            return False
        if self.coverage is None:
            return True
        sample = self.coverage[y1 - self.y : y2 - self.y, x1 - self.x : x2 - self.x]
        if sample.all():
            return False
        # A pixel represents its full half-pixel footprint in stitch coordinates.
        ys, xs = np.nonzero(sample == 0)
        expanded = patch.buffer(2**-0.5)
        return bool(intersects_xy(expanded, xs + x1, ys + y1).any())


class MosaicTopology:
    """Keep only verified byte offsets and a bounded block cache in memory."""

    def __init__(
        self,
        exporter: Callable,
        *,
        cancelled: Cancel,
        plan: LayerStitchRevision | None = None,
        export_source: Callable[[str, Path], None] | None = None,
    ) -> None:
        self._directory = TemporaryDirectory(prefix="kraken-topology-")
        self._path = Path(self._directory.name) / "layer.jsonl"
        self._offsets = array("Q")
        self._plan = plan
        self._export_source = export_source
        self._pairs: set[tuple[str, str]] = set()
        self.notices: list[str] = []
        try:
            exporter(self._path, cancelled=cancelled)
            with VectorExchangeReader(self._path) as reader:
                self.columns, self.rows = reader.columns, reader.rows
                self.header = reader.header
                if plan is not None and fingerprint(plan) != self.header["plan_sha256"]:
                    raise ValueError("Версия плана не совпадает с экспортом слоя")
                offset = reader.stream.tell()
                for block in reader.blocks():
                    _check(cancelled)
                    self._offsets.append(offset)
                    offset = reader.stream.tell()
                    for conflict in block["conflicts"]:
                        if conflict["category"] in {"via", "conductor"}:
                            a, b = sorted(conflict["frame_ids"])
                            self._pairs.add((a, b))
            self._stride = max(1, ceil(16 / self.header["render"]["block_size"]))
            self._read = lru_cache(maxsize=9)(self._read_block)
        except BaseException:
            self._directory.cleanup()
            raise

    def close(self) -> None:
        self._read.cache_clear()
        self._directory.cleanup()

    def __enter__(self) -> MosaicTopology:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def _read_block(self, column: int, row: int) -> _Block:
        with self._path.open("rb") as stream:
            stream.seek(self._offsets[row * self.columns + column])
            record = json.loads(stream.readline(MAX_LINE + 1))
        coverage = None
        if "coverage" in record:
            raw = decode_coverage(record, max_sources=len(self.header["content_inputs"]))
            coverage = np.frombuffer(raw, dtype="<u4").reshape(record["height"], record["width"]) > 0
        features = [(f["category"], shape(f["geometry"])) for f in record["features"]]
        conflicts = [(f["category"], shape(f["geometry"]), f["frame_ids"]) for f in record["conflicts"]]
        return _Block(record["x"], record["y"], record["width"], record["height"], features, conflicts, coverage)

    def _window(self, col: int, row: int, cancelled: Cancel):
        layers = defaultdict(list)
        blocks = []
        stride = self._stride
        x0, y0 = col // stride * stride, row // stride * stride
        for r in range(max(0, y0 - stride), min(y0 + 2 * stride, self.rows)):
            for c in range(max(0, x0 - stride), min(x0 + 2 * stride, self.columns)):
                _check(cancelled)
                block = self._read(c, r)
                blocks.append(block)
                for name, geom in block.features:
                    layers[name].append(geom)
        objects = {}
        for layer, pieces in layers.items():
            _check(cancelled)
            # Recover material across artificial partition edges before measuring track ends.
            objects[layer] = dict(enumerate(get_parts(union_all(pieces))))
        return blocks, objects

    def _owner(self, xy):
        render = self.header["render"]
        left, top, *_ = render["bounds"]
        step = render["block_size"]
        x, y = xy
        return floor(round((x - left + 0.5) / step, 12)), floor(round((y - top + 0.5) / step, 12))

    def _seams(self, cancelled: Cancel):
        groups: defaultdict[tuple[int, int], list[MosaicSite]] = defaultdict(list)
        footprints: list[Polygon] = []
        if self._plan is None or self._export_source is None or not self._pairs:
            return groups, STRtree(footprints)
        tiles = {t.frame_id: t for t in self._plan.tiles}
        bindings = {s["frame_id"]: s for s in self.header["content_inputs"]}
        reference = tiles[self._plan.reference_frame_id]

        @lru_cache(maxsize=2)
        def registered(frame):
            _check(cancelled)
            binding = bindings[frame]
            key = binding["artifact_version_id"]
            path = self._path.parent / f"{key}.cif"
            if not path.exists():
                self._export_source(key, path)
            return register_frame(tiles[frame], reference, path, binding["sha256"])

        for pair in sorted(self._pairs):
            try:
                first, second = registered(pair[0]), registered(pair[1])
            except (OSError, ValueError, ApplicationError, RemoteServerError) as exc:
                self.notices.append(f"Сравнение кадров {pair[0]} и {pair[1]} недоступно: {exc}")
                continue
            for group in repeated_offsets(first, second, cancelled):
                xy = group.sites[0]
                col, row = self._owner(xy)
                finding = TopologyFinding(
                    "seam_shift",
                    group.layer,
                    xy,
                    (),
                    0.98,
                    {
                        "sites": float(len(group.sites)),
                        "dx": group.offset[0],
                        "dy": group.offset[1],
                        "transverse_only": float(group.transverse_only),
                    },
                    group.patch,
                )
                groups[col, row].append(MosaicSite(col, row, finding, pair))
                if group.layer == "via":
                    footprints.extend(group.footprints)
        return groups, STRtree(footprints)

    def scan(self, cancelled: Cancel) -> Iterator[MosaicPage]:
        render = self.header["render"]
        left, top, right, bottom = render["bounds"]
        coverage_bounds = box(left - 0.5, top - 0.5, right - 0.5, bottom - 0.5)
        groups, explained_vias = self._seams(cancelled)
        stride = self._stride
        for y0 in range(0, self.rows, stride):
            for x0 in range(0, self.columns, stride):
                blocks, layers = self._window(x0, y0, cancelled)
                vias = layers.pop("via", {})
                findings = detect_topology(layers, vias, cancelled=cancelled)
                for f in findings:
                    _check(cancelled)
                    col, row = self._owner(f.xy)
                    if not (x0 <= col < x0 + stride and y0 <= row < y0 + stride):
                        continue
                    if f.kind == "shifted_via" and len(explained_vias.query(Point(f.old_xy), predicate="intersects")):
                        continue
                    if not coverage_bounds.covers(f.patch) or any(b.has_unknown(f.patch) for b in blocks):
                        continue
                    frames = {
                        fid
                        for b in blocks
                        for name, geom, ids in b.conflicts
                        if name == f.layer and geom.intersects(f.patch)
                        for fid in ids
                    }
                    groups[col, row].append(MosaicSite(col, row, f, tuple(sorted(frames))))
                for row in range(y0, min(self.rows, y0 + stride)):
                    for col in range(x0, min(self.columns, x0 + stride)):
                        yield MosaicPage(col, row, tuple(groups.pop((col, row), ())))

    def tile_index(self, column: int, row: int, cancelled: Cancel) -> TraceIndex:
        if not (0 <= column < self.columns and 0 <= row < self.rows):
            raise ValueError("Block lies outside the mosaic")
        _, layers = self._window(column, row, cancelled)
        return TraceIndex(
            TraceObject((name, "", key), geom, is_via=name == "via")
            for name, polygons in layers.items()
            for key, geom in polygons.items()
        )

    def preview(self, site: MosaicSite, cancelled: Cancel) -> str:
        if site.finding.kind == "seam_shift":
            features = "дорожек" if site.finding.layer == "conductor" else "переходов"
            return f"Сопоставьте исходные кадры. Смещение регистрации наблюдается на группе {features}."
        index = self.tile_index(site.column, site.row, cancelled)
        return preview_change(index, "", site.finding, cancelled=cancelled)

    def trace_at(self, column: int, row: int, xy: tuple[float, float], cancelled: Cancel):
        index = self.tile_index(column, row, cancelled)
        return _start_at(index, xy)
