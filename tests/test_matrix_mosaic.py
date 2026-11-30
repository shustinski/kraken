from __future__ import annotations

import io

import pytest
from PIL import Image

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from kraken_core.frame_matrix import (
    MatrixAssetRef,
    MatrixItem,
    MatrixSession,
    MatrixViewportResult,
)
from kraken_core.frame_matrix.adapters.memory import MemoryThumbnailStore
from kraken_core.frame_matrix.mosaic import compose_mosaic, mosaic_slot
from kraken_core.frame_matrix.qt import FrameMatrixWidget
from kraken_hub.composition.parts.matrix_viewport import MatrixViewportMixin


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _png(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (12, 8), color)
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def test_compose_mosaic_places_each_source_and_leaves_gaps_clear():
    payload = compose_mosaic(
        width_cells=2,
        height_cells=1,
        images={(0, 0): _png((255, 0, 0)), (1, 0): _png((0, 0, 255))},
    )
    image = Image.open(io.BytesIO(payload))

    assert image.mode == "RGBA"
    assert image.size[0] > image.size[1]
    pixels = image.load()
    assert pixels[image.size[0] // 4, image.size[1] // 2][:3] == (255, 0, 0)
    assert pixels[(image.size[0] * 3) // 4, image.size[1] // 2][:3] == (0, 0, 255)


def test_mosaic_from_cells_reads_each_source_once_and_packs_them():
    from kraken_core.frame_matrix.mosaic import mosaic_from_cells

    seen: list[str] = []

    def read_image(cell: dict) -> bytes | None:
        seen.append(cell["asset"])
        return _png((255, 0, 0) if cell["x"] == 1 else (0, 255, 0))

    payload = mosaic_from_cells(
        (
            {"x": 1, "y": 1, "asset": "a"},
            {"x": 2, "y": 1, "asset": "b"},
            {"x": 9, "y": 9, "asset": "outside"},
        ),
        x1=1,
        y1=1,
        x2=2,
        y2=1,
        orientation="y_down",
        read_image=read_image,
    )
    image = Image.open(io.BytesIO(payload))
    pixels = image.load()

    assert seen == ["a", "b"]
    assert pixels[image.size[0] // 4, image.size[1] // 2][:3] == (255, 0, 0)
    assert pixels[(image.size[0] * 3) // 4, image.size[1] // 2][:3] == (0, 255, 0)


def test_local_matrix_mosaic_reads_a_prepared_tile(tmp_path):
    from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady

    class Project:
        def get_project(self, _project_id):
            return {"width": 2, "height": 1, "revision": "rev-1"}

        def matrix_viewport(self, *_args, **_kwargs):
            return {
                "revision": "rev-1",
                "cells": (
                    {"x": 1, "y": 1, "asset_sha256": "red"},
                    {"x": 2, "y": 1, "asset_sha256": "green"},
                ),
            }

        def read_project_blob(self, _project_id, digest):
            color = (255, 0, 0) if digest == "red" else (0, 255, 0)
            return _png(color)

    class Service(Project, MatrixViewportMixin):
        pass

    service = Service()
    service.matrix_tile_root = tmp_path
    with pytest.raises(MatrixTileNotReady):
        service.matrix_mosaic("project", layer_id="layer", x1=1, y1=1, x2=2, y2=1)
    service.prepare_matrix_tiles("project", layer_id="layer")
    payload = service.matrix_mosaic("project", layer_id="layer", x1=1, y1=1, x2=2, y2=1)
    image = Image.open(io.BytesIO(payload))
    pixels = image.load()

    assert pixels[image.size[0] // 4, image.size[1] // 2][:3] == (255, 0, 0)
    assert pixels[(image.size[0] * 3) // 4, image.size[1] // 2][:3] == (0, 255, 0)
    assert service.matrix_mosaic("project", layer_id="layer", x1=1, y1=1, x2=2, y2=1) == payload


def test_widget_requests_one_mosaic_for_the_visible_tile(qapp):
    calls: list[tuple[int, int, int, int]] = []

    class Assets:
        def load_mosaic(self, *, x1, y1, x2, y2, orientation):
            calls.append((x1, y1, x2, y2))
            assert orientation == "y_down"
            return _png((10, 20, 30))

    view = FrameMatrixWidget(4, 1, asset_source=Assets(), thumbnail_store=MemoryThumbnailStore())
    view.set_session(MatrixSession("mosaic", 4, 1))
    request = view._current_viewport_request()
    items = tuple(MatrixItem(f"frame-{x}", x, 1, asset=MatrixAssetRef(f"asset-{x}", "1")) for x in range(1, 5))
    view._apply_viewport_result(MatrixViewportResult(request, items=items, source_revision="rev"))
    for _key, (_generation, future) in view._mosaic_futures.items():
        future.result(timeout=3)
    view._poll_background_results()

    assert calls == [(1, 1, 4, 1)]
    assert len(view._mosaic_images) == 1
    assert not view._asset_futures
    view.close()


def test_project_application_delegates_matrix_mosaic():
    from kraken_manager.application.project_application import ProjectApplication

    class Operations:
        def matrix_mosaic(self, project_id, **kwargs):
            return project_id, kwargs["orientation"], kwargs["x2"]

    application = ProjectApplication(lambda _project_id: Operations())

    assert application.matrix_mosaic("project", layer_id="layer", x1=1, y1=1, x2=4, y2=1, orientation="y_up") == (
        "project",
        "y_up",
        4,
    )


def test_pyramid_covers_zoomed_out_tiles_from_small_previews(tmp_path):
    from kraken_core.frame_matrix.prepared_tiles import PreparedTilePyramid, tile_rect

    def load_index():
        return "rev", 32, 32, ({"x": 1, "y": 1, "asset_sha256": "aa"}, {"x": 32, "y": 32, "asset_sha256": "bb"})

    def read_image(cell):
        return _png((255, 0, 0) if cell["x"] == 1 else (0, 0, 255))

    pyramid = PreparedTilePyramid(tmp_path / "pyramid", load_index, read_image)
    pyramid.build_now()
    fine = tile_rect(32, 32, 16, 0, 0, "y_down")
    coarse = tile_rect(32, 32, 32, 0, 0, "y_down")

    assert pyramid.read(x1=fine[0], y1=fine[1], x2=fine[2], y2=fine[3], orientation="y_down")
    assert pyramid.read(x1=coarse[0], y1=coarse[1], x2=coarse[2], y2=coarse[3], orientation="y_down")
    assert (tmp_path / "pyramid" / "previews-256").is_dir()


def test_zoom_keeps_the_loaded_mosaic_until_the_new_level_arrives(qapp):
    from PyQt6.QtGui import QColor, QPixmap

    from kraken_core.frame_matrix.qt_parts.viewport_tile_item import _ViewportTileItem

    view = FrameMatrixWidget(32, 32)
    pixmap = QPixmap(256, 256)
    pixmap.fill(QColor(20, 30, 40))
    view._mosaic_revision = "rev"
    view._mosaic_images[(0, 0, 32, "rev", view.orientation().value)] = pixmap
    tile = _ViewportTileItem(view, 1, 0, 16)
    pieces = view._mosaic_pieces(tile)

    assert len(pieces) == 1
    image, source, _dest = pieces[0]
    assert image is pixmap
    assert source.left() == 128
    assert source.top() == 0
    assert source.width() == 128
    view.close()


def test_far_zoom_uses_the_layer_overview_when_it_is_larger_than_the_matrix(qapp):
    from PyQt6.QtGui import QColor, QPixmap

    from kraken_core.frame_matrix.qt_parts.viewport_tile_item import _ViewportTileItem

    view = FrameMatrixWidget(40, 40)
    overview = QPixmap(64, 64)
    overview.fill(QColor(12, 34, 56))
    view._mosaic_revision = "rev"
    view._mosaic_images[(0, 0, 64, "rev", view.orientation().value)] = overview
    tile = _ViewportTileItem(view, 1, 0, 16)
    pieces = view._mosaic_pieces(tile)

    assert len(pieces) == 1
    image, source, _dest = pieces[0]
    assert image is overview
    assert source.left() > 0
    view.close()


def test_y_up_slot_puts_the_larger_coordinate_at_the_top():
    assert mosaic_slot(2, 5, x1=2, y1=4, x2=3, y2=5, orientation="y_up") == (0, 0)
    assert mosaic_slot(2, 4, x1=2, y1=4, x2=3, y2=5, orientation="y_down") == (0, 0)


def test_close_zoom_tile_gives_one_frame_the_whole_mosaic_edge(tmp_path):
    import io

    from PIL import Image

    from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady, PreparedTilePyramid

    def load_index():
        return "rev", 32, 32, ({"x": 3, "y": 5, "asset_sha256": "cc"},)

    def read_image(cell):
        del cell
        image = Image.new("RGB", (1024, 1024))
        for x in range(0, 1024, 64):
            image.paste((255, 255, 255), (x, 0, x + 32, 1024))
        output = io.BytesIO()
        image.save(output, "PNG")
        return output.getvalue()

    pyramid = PreparedTilePyramid(tmp_path / "pyramid", load_index, read_image)
    pyramid.build_now()
    with pytest.raises(MatrixTileNotReady):
        pyramid.read(x1=3, y1=5, x2=3, y2=5, orientation="y_down")
    pyramid.build_now()
    payload = pyramid.read(x1=3, y1=5, x2=3, y2=5, orientation="y_down")

    with Image.open(io.BytesIO(payload)) as tile:
        assert tile.size == (256, 256)
        row = [tile.getpixel((x, 128))[0] for x in range(256)]
    # 16 white stripes survive: the frame was not squeezed into a 16 px slot.
    edges = sum(1 for left, right in zip(row, row[1:]) if (left > 128) != (right > 128))
    assert edges >= 28


def test_prepared_tile_notifies_when_requested_tile_becomes_ready(tmp_path):
    from kraken_core.frame_matrix.prepared_tiles import PreparedTilePyramid

    notices = []
    pyramid = PreparedTilePyramid(
        tmp_path / "tiles", lambda: ("rev", 32, 32, ()), lambda _cell: None, on_ready=lambda: notices.append(True)
    )
    pyramid.build_now()
    baseline = len(notices)
    pyramid._urgent.put(("y_down", 3, 5, 3, 5))
    pyramid.build_now()
    assert len(notices) > baseline


def test_regenerate_removes_old_tiles_and_previews_before_rebuilding(tmp_path):
    from kraken_core.frame_matrix.prepared_tiles import PreparedTilePyramid

    reads = []
    pyramid = PreparedTilePyramid(
        tmp_path / "tiles",
        lambda: ("rev", 1, 1, ({"x": 1, "y": 1, "asset_sha256": "aabb"},)),
        lambda _cell: reads.append(True) or None,
    )
    pyramid.build_now()
    initial_reads = len(reads)
    old_tile = next(pyramid.directory.rglob("*.png"))
    preview = pyramid._preview_path("aabb")
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_bytes(b"old preview")

    pyramid.regenerate_now()

    assert not preview.exists()
    assert old_tile.is_file()
    assert len(reads) == initial_reads * 2


def test_remote_unprepared_tile_is_a_retry_not_an_image_error():
    from types import SimpleNamespace

    from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady
    from kraken_hub.infrastructure.remote.parts.remove_layer_pipeline_action import RemoveLayerPipelineActionMixin

    class Http:
        def iter_bytes(self, *_args, **_kwargs):
            return iter(())

    class Client(RemoveLayerPipelineActionMixin):
        _http = Http()
        auth = SimpleNamespace(access_token="token")

    with pytest.raises(MatrixTileNotReady):
        Client().matrix_mosaic("project", layer_id="layer", x1=1, y1=1, x2=1, y2=1)


def test_server_reports_unprepared_tile_as_accepted_retry():
    from fastapi.testclient import TestClient

    from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady
    from kraken_server.app import create_app
    from kraken_server.services import InMemoryServerServices

    class Services(InMemoryServerServices):
        def matrix_mosaic(self, *_args, **_kwargs):
            raise MatrixTileNotReady("matrix tile is not prepared")

        def regenerate_matrix_tiles(self, *_args, **_kwargs):
            return 1

    client = TestClient(create_app(services=Services(), development=True))
    created = client.post(
        "/api/v1/projects",
        headers={"Authorization": "Bearer developer", "Idempotency-Key": "tiles-project"},
        json={"name": "Tiles", "width": 1, "height": 1},
    )
    assert created.status_code == 201, created.text
    project_id = created.json()["project_id"]
    response = client.get(
        f"/api/v1/projects/{project_id}/viewport-mosaic",
        headers={"Authorization": "Bearer developer"},
        params={"layer_id": "layer", "x1": 1, "y1": 1, "x2": 1, "y2": 1, "pending": "accepted"},
    )
    assert response.status_code == 202
    assert response.content == b""
    legacy = client.get(
        f"/api/v1/projects/{project_id}/viewport-mosaic",
        headers={"Authorization": "Bearer developer"},
        params={"layer_id": "layer", "x1": 1, "y1": 1, "x2": 1, "y2": 1},
    )
    assert legacy.status_code == 404
    regenerate = client.post(
        f"/api/v1/projects/{project_id}/thumbnails/regenerate",
        headers={"Authorization": "Bearer developer"},
        params={"layer_id": "layer"},
    )
    assert regenerate.status_code == 202, regenerate.text
    assert regenerate.json() == {"layers": 1}


def test_regeneration_targets_only_selected_layer_and_all_its_active_views(tmp_path):
    from kraken_core.frame_matrix.prepared_tiles import _directory_name
    from kraken_server.persistent_services_parts.matrix_viewport import MatrixViewportMixin as ServerMatrix

    class Pyramid:
        def __init__(self, directory):
            self.calls = 0
            self.directory = directory

        def regenerate(self):
            self.calls += 1

    first, filtered, other = (Pyramid(tmp_path / name) for name in ("first", "filtered", "other"))

    class Service(ServerMatrix):
        _prepared_pyramids = {
            ("project", "first", ()): first,
            ("project", "first", ("image",)): filtered,
            ("project", "other", ()): other,
        }

        def get_project(self, _project_id):
            return {"id": "project"}

        def list_layers(self, _project_id):
            return [{"id": "first"}, {"id": "other"}]

    service = Service()
    service.matrix_tile_root = tmp_path
    unopened = tmp_path / _directory_name(("project", "first")) / "unopened-view"
    unopened.mkdir(parents=True)
    (unopened / "old.png").write_bytes(b"old")
    assert service.regenerate_matrix_tiles("project", layer_id="first") == 1
    assert not unopened.exists()
    assert (first.calls, filtered.calls, other.calls) == (1, 1, 0)
    assert service.regenerate_matrix_tiles("project") == 2
    assert (first.calls, filtered.calls, other.calls) == (2, 2, 1)


def test_existing_flat_tile_cache_moves_into_layer_scope(tmp_path):
    from types import SimpleNamespace

    from kraken_core.frame_matrix.prepared_tiles import _directory_name, pyramid_for, schedule_key

    key = schedule_key("project", "layer", ("image",))
    old = tmp_path / _directory_name(key)
    old.mkdir()
    (old / "current").write_text("old-token", encoding="utf-8")
    owner = SimpleNamespace(matrix_tile_root=tmp_path)

    pyramid = pyramid_for(owner, key, lambda: ("rev", 1, 1, ()), lambda _cell: None)

    assert pyramid.directory == tmp_path / _directory_name(("project", "layer")) / _directory_name(key)
    assert (pyramid.directory / "current").read_text(encoding="utf-8") == "old-token"
    assert not old.exists()


def test_tile_wake_cancels_pending_backoff_retry(qtbot):
    from kraken_core.frame_matrix.qt_parts.poll_background_results import PollBackgroundResultsMixin

    class Matrix(PollBackgroundResultsMixin):
        def __init__(self):
            self.calls = 0

        def _retry_mosaics(self):
            self.calls += 1

    matrix = Matrix()
    matrix._schedule_mosaic_retry(backoff=True)
    matrix._retry_mosaics_now()
    qtbot.wait(900)
    assert matrix.calls == 1


def test_mosaic_level_follows_zoom_below_the_graphics_tile(qapp):
    view = FrameMatrixWidget(64, 64)
    view.set_zoom_factor(view.MAX_ZOOM)
    assert view._effective_tile_cells() == view.BASE_TILE_CELLS
    assert view._mosaic_tile_cells() == 1
    view.set_zoom_factor(0.05)
    assert view._mosaic_tile_cells() == view._effective_tile_cells()
    view.close()


def test_decoded_thumbnails_obey_byte_and_item_budgets(qapp):
    from PyQt6.QtGui import QPixmap

    view = FrameMatrixWidget(4, 4)
    view._MAX_DECODED_THUMBNAILS = 10
    view._MAX_DECODED_THUMBNAIL_BYTES = 8_000
    try:
        for index in range(4):
            view._remember_thumbnail(_key_for_budget(index), QPixmap(40, 40))
        assert len(view._decoded_thumbnails) == 1
        assert _key_for_budget(3) in view._decoded_thumbnails
    finally:
        view.close()


def _key_for_budget(index: int):
    from kraken_core.frame_matrix.storage import ThumbnailKey

    return ThumbnailKey(f"budget-{index}", "r", 0, 40, 40)


def test_mosaic_retention_bounds_coarse_levels(qapp):
    from PyQt6.QtGui import QPixmap
    from kraken_core.frame_matrix.qt_parts.poll_background_results import _trim_fine_mosaics

    images = {}
    for index in range(10):
        images[(index, 0, 16, "r", "y_down")] = QPixmap(40, 40)
    _trim_fine_mosaics(images, 16, limit=4, max_bytes=16_000)
    assert len(images) <= 2
    assert (9, 0, 16, "r", "y_down") in images


def test_gui_poll_stops_after_time_budget(qapp):
    import time
    from concurrent.futures import Future
    from kraken_core.frame_matrix.storage import ThumbnailRecord

    view = FrameMatrixWidget(8, 8)
    view._MAX_GUI_POLL_MS = 5
    for index in range(5):
        future = Future()
        future.set_result(ThumbnailRecord(_key_for_budget(index), b"invalid"))
        view._asset_futures[(index + 1, 1)] = (view._viewport_generation, future)
    original = view._cached_thumbnail

    def slow_lookup(key):
        time.sleep(0.01)
        return original(key)

    view._cached_thumbnail = slow_lookup
    try:
        view._poll_background_results()
        assert len(view._asset_futures) >= 4
    finally:
        view.close()


def test_cancelled_thumbnail_is_not_reported_as_load_failure(qapp):
    from concurrent.futures import Future

    view = FrameMatrixWidget(4, 4)
    future = Future()
    future.cancel()
    view._asset_futures[(1, 1)] = (view._viewport_generation, future)
    errors = []
    view._report_matrix_error = errors.append
    try:
        view._poll_background_results()
        assert not errors
        assert not view._asset_futures
    finally:
        view.close()


def test_viewport_source_receives_cooperative_cancellation(qapp):
    import threading

    started = threading.Event()
    cancelled = threading.Event()

    class Source:
        def load_viewport(self, request, cancellation=None):
            started.set()
            if cancellation is not None:
                while not cancellation.cancelled:
                    cancelled.wait(0.01)
                cancelled.set()
            return MatrixViewportResult(request)

    view = FrameMatrixWidget(8, 8, data_source=Source())
    try:
        view.set_session(MatrixSession("cancel-view", 8, 8))
        view._request_visible_viewport()
        assert started.wait(timeout=2)
        view.set_data_source(None)
        assert cancelled.wait(timeout=2)
    finally:
        view.close()


def test_close_zoom_paints_one_cell_mosaics_over_the_graphics_tile(qapp):
    from PyQt6.QtGui import QColor, QPixmap

    from kraken_core.frame_matrix.qt_parts.viewport_tile_item import _ViewportTileItem

    view = FrameMatrixWidget(32, 32)
    view.set_zoom_factor(view.MAX_ZOOM)
    orientation = view.orientation().value
    coarse = QPixmap(256, 256)
    coarse.fill(QColor(20, 30, 40))
    sharp = QPixmap(256, 256)
    sharp.fill(QColor(200, 30, 40))
    view._mosaic_revision = "rev"
    view._mosaic_images[(0, 0, 16, "rev", orientation)] = coarse
    view._mosaic_images[(2, 3, 1, "rev", orientation)] = sharp
    view._mosaic_requested = {(2, 3, 1, "rev", orientation), (4, 4, 1, "rev", orientation)}
    view._mosaic_requested_cells = 1
    tile = _ViewportTileItem(view, 0, 0, 16)

    pieces = view._mosaic_pieces(tile)
    # One child is still loading, so the coarse tile stays underneath.
    assert [piece[0] for piece in pieces] == [coarse, sharp]
    _image, source, dest = pieces[1]
    assert source.width() == 256
    assert dest.left() == 2 * view.CELL_PITCH
    assert dest.top() == 3 * view.CELL_PITCH
    assert dest.width() == view.CELL_PITCH

    view._mosaic_requested = {(2, 3, 1, "rev", orientation)}
    assert [piece[0] for piece in view._mosaic_pieces(tile)] == [sharp]
    view.close()


def test_small_source_fills_the_whole_slot():
    from PIL import Image

    source = Image.new("RGB", (128, 64), (250, 250, 250))
    output = io.BytesIO()
    source.save(output, "PNG")

    payload = compose_mosaic(width_cells=1, height_cells=1, images={(0, 0): output.getvalue()})

    with Image.open(io.BytesIO(payload)) as tile:
        assert tile.size == (256, 256)
        # Wide frame: full width, half height, centred vertically.
        assert tile.getbbox() == (0, 64, 256, 192)


def test_urgent_tiles_are_written_smallest_first(tmp_path):
    from kraken_core.frame_matrix.prepared_tiles import PreparedTilePyramid

    pyramid = PreparedTilePyramid(tmp_path / "pyramid", lambda: ("rev", 70, 70, ()), lambda _cell: None)
    written = []
    pyramid._write_tile = lambda orientation, x1, y1, x2, y2, cells=None: written.append((x1, y1, x2, y2))
    pyramid._urgent.put(("y_down", 1, 1, 70, 70))
    pyramid._urgent.put(("y_down", 17, 1, 20, 4))
    pyramid._urgent.put(("y_down", 1, 1, 16, 16))
    pyramid._urgent.put(("y_down", 5, 5, 5, 5))

    pyramid._drain_urgent()

    # The whole-matrix overview no longer blocks the tiles on screen.
    assert written == [(5, 5, 5, 5), (17, 1, 20, 4), (1, 1, 16, 16), (1, 1, 70, 70)]


def test_connection_errors_are_retried_not_reported():
    from kraken_core.frame_matrix.qt_parts.poll_background_results import _transient_mosaic_error

    class RemoteServerError(RuntimeError):
        pass

    try:
        try:
            raise TimeoutError("timed out")
        except TimeoutError as exc:
            raise RemoteServerError("Cannot reach Kraken Server at http://127.0.0.1:8080") from exc
    except RemoteServerError as wrapped:
        assert _transient_mosaic_error(wrapped)
    assert _transient_mosaic_error(ConnectionResetError())
    assert not _transient_mosaic_error(ValueError("broken png"))
