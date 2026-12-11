from __future__ import annotations

import hashlib
import time
from io import BytesIO
from pathlib import Path
from threading import Event, Lock

import pytest
from PIL import Image
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from kraken_core.frame_matrix import MatrixSession
from kraken_core.frame_matrix.adapters.sqlite import ShardedSQLiteThumbnailStore
from kraken_core.frame_matrix.mosaic import MOSAIC_EDGE
from kraken_core.frame_matrix.prepared_tiles import PreparedTilePyramid
from kraken_core.frame_matrix.qt import FrameMatrixMinimap
from kraken_hub.presentation.qt.layer_matrix import LayerFrameMatrixWidget
from kraken_hub.presentation.qt.matrix_source import KrakenMatrixDataSource

SIZE = 48
GREEN, RED = 1, 0


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class LayerServer:
    """Prepared layers whose matrix revision depends on the requested viewport, like Kraken Server."""

    def __init__(self, directory: Path, stamps: dict[str, str]):
        self.pngs, self.cells, self.pyramids = {}, {}, {}
        self.mosaic_calls: list[str] = []
        self.gates: dict[str, Event] = {}
        self._lock = Lock()
        for name, color in (("A", (20, 230, 20)), ("B", (230, 20, 20))):
            output = BytesIO()
            Image.new("RGB", (MOSAIC_EDGE, MOSAIC_EDGE), color).save(output, "PNG")
            png = output.getvalue()
            digest = hashlib.sha256(png).hexdigest()
            self.pngs[digest] = png
            cells = tuple(
                {"x": x, "y": y, "asset_sha256": digest, "asset_source_key": digest, "status": "image_ready"}
                for y in range(1, SIZE + 1)
                for x in range(1, SIZE + 1)
            )
            self.cells[name] = cells
            pyramid = PreparedTilePyramid(
                directory / name,
                lambda c=cells, s=stamps[name]: (s, SIZE, SIZE, c),
                lambda cell: self.pngs[cell["asset_sha256"]],
            )
            pyramid.build_now()
            self.pyramids[name] = pyramid
        self.stamps = stamps

    def matrix_viewport(self, project_id, *, layer_id, representation_ids, x1, y1, x2, y2, lod, **options):
        inside = [c for c in self.cells[layer_id] if x1 <= c["x"] <= x2 and y1 <= c["y"] <= y2]
        if lod:
            span = 1 << lod
            buckets = {}
            for cell in inside:
                bx, by = (cell["x"] - 1) // span, (cell["y"] - 1) // span
                bucket = buckets.setdefault((bx, by), {
                    "bounds": {"x1": bx * span + 1, "y1": by * span + 1,
                               "x2": min(SIZE, bx * span + span), "y2": min(SIZE, by * span + span)},
                    "materialized_count": 0, "status_counts": {},
                })
                bucket["materialized_count"] += 1
            return {"revision": self.stamps[layer_id], "cells": (), "aggregates": tuple(buckets.values())}
        rows = [{**cell, "preview_bytes": self.pngs[cell["asset_sha256"]]} for cell in inside]
        return {"revision": self.stamps[layer_id], "cells": rows}

    matrix_detail_viewport = matrix_viewport

    def matrix_mosaic(self, project_id, *, layer_id, representation_ids, **rect):
        with self._lock:
            self.mosaic_calls.append(layer_id)
        gate = self.gates.get(layer_id)
        if gate is not None:
            assert gate.wait(5), "mosaic gate timed out"
        return self.pyramids[layer_id].read(**rect)


def colored_pixels(minimap, channel: int) -> int:
    image = minimap.grab().toImage()
    count = 0
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            channels = (color.red(), color.green(), color.blue())
            others = max(value for index, value in enumerate(channels) if index != channel)
            if channels[channel] > 100 and channels[channel] > 2 * others:
                count += 1
    return count


def wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QTest.qWait(10)
        if predicate():
            return True
    return predicate()


def show_layer(view, source, layer_id: str) -> None:
    """The Hub main-window layer switch: drop the old source, then open the new layer session."""
    view.set_data_source(None)
    source.set_context(layer_id="", representation_ids=())
    source.set_context(layer_id=layer_id, representation_ids=(), matrix_width=SIZE)
    view.set_session(MatrixSession("project", SIZE, SIZE, source_revision=f"1:{layer_id}:"), data_source=source)


@pytest.fixture
def matrix(qapp, tmp_path):
    views = []

    def open_matrix(zoom: float):
        view = LayerFrameMatrixWidget(SIZE, SIZE, thumbnail_store=ShardedSQLiteThumbnailStore(tmp_path / "client"))
        view.resize(500, 400)
        view.show()
        view.set_zoom_factor(zoom)
        views.append(view)
        return view, FrameMatrixMinimap(view)

    yield open_matrix
    for view in views:
        view.close()
        view.deleteLater()
    QTest.qWait(30)


@pytest.mark.parametrize("zoom", [0.05, 3.0])
def test_layers_with_equal_server_revision_keep_their_own_minimap(tmp_path, matrix, zoom):
    server = LayerServer(tmp_path / "server", {"A": "7", "B": "7"})
    view, minimap = matrix(zoom)
    source = KrakenMatrixDataSource(server, project_id="project", matrix_width=SIZE)

    show_layer(view, source, "A")
    assert wait_for(lambda: colored_pixels(minimap, GREEN) > 300)
    show_layer(view, source, "B")

    assert wait_for(lambda: colored_pixels(minimap, RED) > 300)
    assert colored_pixels(minimap, GREEN) == 0


def start_layer_with_blocked_tiles(tmp_path, matrix):
    server = LayerServer(tmp_path / "server", {"A": "2026-12-01T10:00:00", "B": "2026-12-01T11:00:00"})
    gate = Event()
    server.gates["A"] = gate
    view, minimap = matrix(0.25)
    source = KrakenMatrixDataSource(server, project_id="project", matrix_width=SIZE)
    show_layer(view, source, "A")
    assert wait_for(lambda: view._thumbnail_cache is not None and view._thumbnail_cache.pending_count > 0)
    return server, gate, view, minimap, source


def test_switching_layer_drops_queued_tiles_of_previous_layer(tmp_path, matrix):
    server, gate, view, _minimap, source = start_layer_with_blocked_tiles(tmp_path, matrix)
    try:
        show_layer(view, source, "B")

        assert view._thumbnail_cache.pending_count == 0
    finally:
        gate.set()


def test_tiles_of_abandoned_layer_do_not_poison_its_cache(tmp_path, matrix):
    server, gate, view, minimap, source = start_layer_with_blocked_tiles(tmp_path, matrix)
    try:
        show_layer(view, source, "B")
        gate.set()
        assert wait_for(lambda: colored_pixels(minimap, RED) > 300)

        show_layer(view, source, "A")
        assert wait_for(lambda: colored_pixels(minimap, GREEN) > 300)
        QTest.qWait(300)

        assert colored_pixels(minimap, RED) == 0
        assert colored_pixels(view.viewport(), RED) == 0
    finally:
        gate.set()
