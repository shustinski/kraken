from __future__ import annotations

import base64
import hashlib
import os
import time
from io import BytesIO
from pathlib import Path
from threading import Event

import pytest
from PIL import Image
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from kraken_core.frame_matrix import MatrixSession
from kraken_core.frame_matrix.adapters.sqlite import ShardedSQLiteThumbnailStore
from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady, PreparedTilePyramid
from kraken_core.frame_matrix.qt import FrameMatrixMinimap
from kraken_hub.presentation.qt.layer_matrix import LayerFrameMatrixWidget
from kraken_hub.presentation.qt.matrix_source import KrakenMatrixDataSource


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class PreparedLayerService:
    def __init__(self, directory: Path, payload_kind: str):
        self.payload_kind = payload_kind
        self.layers = {}
        self.cells = {}
        self.pngs = {}
        self.pages_allowed = Event()
        self.metadata_allowed = Event()
        self.metadata_allowed.set()
        self.page_reads = 0
        self.mosaic_reads = 0
        self.not_ready_once = set()
        self.blocked_overviews = {}
        self.completed_layers = []
        for name, color in (("A", (20, 230, 20)), ("B", (230, 20, 20))):
            output = BytesIO()
            Image.new("RGB", (180, 180), color).save(output, "PNG")
            png = output.getvalue()
            digest = hashlib.sha256(png).hexdigest()
            self.pngs[digest] = png
            cells = tuple(
                {"x": x, "y": y, "asset_sha256": digest, "asset_source_key": digest, "status": "ready", "png": png}
                for y in (1, 2)
                for x in (1, 2)
            )
            self.cells[name] = cells
            pyramid = PreparedTilePyramid(
                directory / name, lambda n=name, c=cells: (n, 2, 2, c), lambda cell: self.pngs[cell["asset_sha256"]]
            )
            pyramid.build_now()
            self.layers[name] = pyramid

    def matrix_viewport(self, project_id, *, layer_id, representation_ids, x1, y1, x2, y2, lod, **kwargs):
        assert self.metadata_allowed.wait(5), "metadata gate timed out"
        time.sleep(0.05)
        cells = []
        for item in self.cells[layer_id]:
            if not (x1 <= item["x"] <= x2 and y1 <= item["y"] <= y2):
                continue
            row = {key: value for key, value in item.items() if key != "png"}
            row["preview_png" if self.payload_kind == "remote-json" else "preview_bytes"] = (
                base64.b64encode(item["png"]).decode("ascii") if self.payload_kind == "remote-json" else item["png"]
            )
            cells.append(row)
        return {"revision": layer_id, "cells": cells}

    matrix_detail_viewport = matrix_viewport

    def matrix_mosaic(self, project_id, *, layer_id, representation_ids, **rect):
        self.mosaic_reads += 1
        if layer_id in self.not_ready_once:
            self.not_ready_once.remove(layer_id)
            raise MatrixTileNotReady("matrix tile is not prepared")
        gate = self.blocked_overviews.get(layer_id)
        if gate is not None:
            assert gate.wait(5), "overview gate timed out"
        result = self.layers[layer_id].read(**rect)
        self.completed_layers.append(layer_id)
        return result

    def matrix_raster_index(self, project_id, *, layer_id, representation_ids):
        values = self.layers[layer_id].raster_revisions((layer_id, "v1"))
        return {"pages": [(x, y, digest) for (x, y), digest in values.items()]}

    def matrix_raster_page(self, project_id, *, layer_id, representation_ids, column, row):
        assert self.pages_allowed.wait(5), "raster gate timed out"
        self.page_reads += 1
        return self.layers[layer_id].raster_page(column, row, lambda cell: self.pngs[cell["asset_sha256"]])


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        QTest.qWait(10)
        if predicate():
            return
    assert predicate()


def select_layer(view, service, name):
    source = KrakenMatrixDataSource(service, project_id="reopen-project", layer_id=name, matrix_width=2)
    view.set_session(MatrixSession("reopen-project", 2, 2, source_revision=name), data_source=source)


def new_view(directory, service):
    view = LayerFrameMatrixWidget(2, 2, thumbnail_store=ShardedSQLiteThumbnailStore(directory))
    view.resize(420, 320)
    view.show()
    view.set_zoom_factor(8)
    minimap = FrameMatrixMinimap(view)
    select_layer(view, service, "A")
    return view, minimap


def color_pixels(minimap, channel):
    image = minimap.grab().toImage()
    count = 0
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            channels = (color.red(), color.green(), color.blue())
            if channels[channel] > 100 and channels[channel] > 2 * max(
                value for i, value in enumerate(channels) if i != channel
            ):
                count += 1
    return count


def capture(minimap, name):
    destination = os.getenv("KRAKEN_MINIMAP_EVIDENCE_DIR")
    if destination:
        path = Path(destination)
        path.mkdir(parents=True, exist_ok=True)
        assert minimap.grab().save(str(path / f"{name}.png"))


@pytest.mark.parametrize("payload_kind", ["local-bytes", "remote-json"])
def test_minimap_survives_persistent_raster_reopen_and_layer_switch(qapp, tmp_path, payload_kind):
    service = PreparedLayerService(tmp_path / "server", payload_kind)
    store = tmp_path / "client"
    view, minimap = new_view(store, service)
    try:
        wait_for(lambda: bool(view._mosaic_images))
        assert color_pixels(minimap, 1) > 100
        capture(minimap, f"{payload_kind}-first")
        service.pages_allowed.set()
        wait_for(lambda: view._raster_pages.digest(1, 1) is not None)
    finally:
        service.pages_allowed.set()
        service.metadata_allowed.set()
        view.close()
        view.deleteLater()
        QTest.qWait(30)

    # Reopen into the same on-disk thumbnail/raster store with fresh Qt objects.
    service.metadata_allowed.clear()
    before = service.page_reads
    view, minimap = new_view(store, service)
    try:
        wait_for(lambda: view._raster_pages.digest(1, 1) is not None)
        assert service.page_reads == before, "reopen should read persisted raster cache"
        service.metadata_allowed.set()
        wait_for(lambda: view._last_applied_signature is not None)
        QTest.qWait(200)
        capture(minimap, f"{payload_kind}-reopened")
        assert color_pixels(minimap, 1) > 100
        for layer, channel in [("B", 0), ("A", 1)]:
            service.metadata_allowed.clear()
            select_layer(view, service, layer)
            wait_for(lambda: view._raster_pages.digest(1, 1) is not None)
            assert color_pixels(minimap, 1 if layer == "B" else 0) == 0, "old layer imagery leaked during loading"
            service.metadata_allowed.set()
            wait_for(lambda: view._last_applied_signature is not None)
            QTest.qWait(200)
            assert color_pixels(minimap, channel) > 100
            capture(minimap, f"{payload_kind}-switch-{layer}")
    finally:
        service.pages_allowed.set()
        service.metadata_allowed.set()
        view.close()
        view.deleteLater()
        QTest.qWait(30)


def test_raster_only_minimap_retries_overview_when_preparation_finishes(qapp, tmp_path):
    service = PreparedLayerService(tmp_path / "server", "local-bytes")
    service.pages_allowed.set()
    service.metadata_allowed.clear()
    service.not_ready_once.add("A")
    view, minimap = new_view(tmp_path / "client", service)
    try:
        wait_for(lambda: view._raster_pages.digest(1, 1) is not None)
        service.metadata_allowed.set()
        wait_for(lambda: view._last_applied_signature is not None)
        wait_for(lambda: service.mosaic_reads >= 2 and color_pixels(minimap, 1) > 100)
        assert not view._mosaic_requested, "visible cells should be served by raster pages"
        capture(minimap, "overview-retried")
    finally:
        service.metadata_allowed.set()
        view.close()
        view.deleteLater()
        QTest.qWait(30)


def test_late_previous_layer_overview_cannot_replace_current_minimap(qapp, tmp_path):
    service = PreparedLayerService(tmp_path / "server", "remote-json")
    service.pages_allowed.set()
    old_layer = Event()
    service.blocked_overviews["A"] = old_layer
    view, minimap = new_view(tmp_path / "client", service)
    try:
        wait_for(lambda: service.mosaic_reads > 0)
        select_layer(view, service, "B")
        wait_for(lambda: color_pixels(minimap, 0) > 100)
        old_layer.set()
        wait_for(lambda: "A" in service.completed_layers)
        QTest.qWait(100)
        assert color_pixels(minimap, 0) > 100
        assert color_pixels(minimap, 1) == 0
        capture(minimap, "late-A-keeps-B")
    finally:
        old_layer.set()
        service.metadata_allowed.set()
        view.close()
        view.deleteLater()
        QTest.qWait(30)
