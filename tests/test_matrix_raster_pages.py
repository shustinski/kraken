from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from kraken_core.frame_matrix.prepared_tiles import PreparedTilePyramid
from kraken_core.frame_matrix.qt_parts.raster_pages import _load_page
from kraken_core.frame_matrix.transport import pack_details, unpack_details
from kraken_hub.composition.catalog import DualCatalogService


def test_large_page_starts_disk_write_without_waiting_for_more_pages(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from kraken_core.frame_matrix.adapters.sqlite import ShardedSQLiteThumbnailStore
    from kraken_core.frame_matrix.storage import StoreNamespace, StorePolicy, ThumbnailKey, ThumbnailRecord

    store = ShardedSQLiteThumbnailStore(tmp_path)
    store.open(StoreNamespace("matrix", "large-page"), StorePolicy(batch_delay_ms=1500))
    started = Event()
    write = store._write_records

    def observe(records):
        started.set()
        write(records)

    store._write_records = observe
    key = ThumbnailKey("page", "rev", 0, 180, 180, "raster")
    try:
        with ThreadPoolExecutor(1) as pool:
            saved = pool.submit(store.put, ThumbnailRecord(key, bytes(1024**2)))
            assert started.wait(0.75)
            saved.result(5)
        assert store.get(key).key == key
    finally:
        store.close()


def test_cold_server_uses_scoped_manifest_and_reads_selected_pixels(tmp_path):
    from kraken_core.frame_matrix.qt_parts.raster_pages import _read_window

    points = [(1, 1), (8, 8), (9, 8)]
    cells = [dict(x=x, y=y, asset_sha256=str(i) * 64) for i, (x, y) in enumerate(points, 1)]
    stamp = ("raster-db-v1", "one", 4)
    initial = PreparedTilePyramid(tmp_path, lambda: ("v", 9, 8, cells), lambda _: None)
    initial.raster_revisions(stamp)
    for i, cell in enumerate(cells, 1):
        preview = BytesIO()
        Image.new("L", (180, 180), i * 30).save(preview, "PNG")
        cell["png"] = preview.getvalue()
    initial.frame_tile = lambda cell: next(row["png"] for row in cells if row["x"] == cell["x"])
    for x in (0, 1):
        initial.raster_page(x, 0, initial.frame_tile, read_pixels=initial.frame_pixels)
    reopened = PreparedTilePyramid(tmp_path, lambda: pytest.fail("rescanned a current layer"), lambda _: None)
    requested = {(1, 1), (9, 8)}
    images = _read_window(lambda masks: reopened.read_raster_window(masks, stamp, reopened), requested)
    assert {p: image.pixelColor(90, 90).red() for p, (_, image) in images.items()} == {(1, 1): 30, (9, 8): 90}
    updated = PreparedTilePyramid(tmp_path, lambda: ("v2", 9, 8, cells[:1]), lambda _: None)
    assert set(updated.raster_revisions(("raster-db-v1", "one", 5))) == {(0, 0)}


def test_catalog_routes_real_detail_request_and_preserves_local_fallback():
    calls = []
    catalog = object.__new__(DualCatalogService)
    catalog._remote_ids = {"remote"}
    catalog.remote = SimpleNamespace(
        supports_known_previews=True,
        supports_preview_prefixes=True,
        matrix_detail_viewport=lambda project, **opts: calls.append((project, opts)),
    )
    catalog.local = SimpleNamespace(matrix_viewport=lambda project, **opts: calls.append((project, opts)))
    catalog.matrix_detail_viewport("remote", layer_id="a", known_previews="one", known_prefixes="two")
    catalog.matrix_detail_viewport("local", layer_id="b", known_previews="one", known_prefixes="two")
    assert calls == [
        ("remote", {"layer_id": "a", "known_previews": "one", "known_prefixes": "two"}),
        ("local", {"layer_id": "b"}),
    ]


def test_page_retains_exact_pixels_on_server_and_client_disk(tmp_path):
    image = BytesIO()
    Image.new("L", (180, 180), 37).save(image, "PNG")
    raw = image.getvalue()
    cells = ({"x": 9, "y": 1, "asset_sha256": "a" * 64},)
    pyramid = PreparedTilePyramid(tmp_path, lambda: ("1", 10, 3, cells), lambda _: raw)
    pyramid.build_now()
    page = pyramid.raster_page(1, 0, lambda cell: raw)
    assert pyramid.raster_page(1, 0, lambda _: pytest.fail("page should be on disk")) == page
    assert unpack_details(page)["cells"] == [cells[0] | {"preview_bytes": raw}]
    decoded, mapped = _load_page((1, 0), lambda *_: page, True)
    assert mapped
    digest, result = decoded[9, 1]
    assert digest == cells[0]["asset_sha256"]
    assert result.pixelColor(100, 100).red() == 37
    assert result.sizeInBytes() == 180 * 180


def test_binary_viewport_preserves_sparse_rows_and_rejects_corruption():
    payload = {"cells": [{"x": 1, "preview_bytes": b"png"}, {"x": 2}], "revision": "3"}
    packet = pack_details(payload)
    assert unpack_details(packet) == payload
    for bad in (packet[:2], packet[:-1], packet + b"!", b"\x00\x00\x01\xff{}"):
        with pytest.raises(ValueError):
            unpack_details(bad)


def test_unprepared_window_decodes_only_requested_source_frames(tmp_path):
    from kraken_core.frame_matrix.transport import raster_masks

    cells = [{"x": x, "y": 1, "asset_sha256": str(x) * 64} for x in range(1, 9)]
    pyramid = PreparedTilePyramid(tmp_path, lambda: ("one", 8, 1, cells), lambda _: None)
    loaded = []

    def frame_pixels(cell):
        loaded.append(cell["x"])
        return {"preview_bytes": b"prepared"}

    pyramid.frame_pixels = frame_pixels
    data = pyramid.read_raster_window(raster_masks([(2, 1), (8, 1)]), "one", pyramid)
    assert loaded == [2, 8]
    assert [cell["x"] for cell in unpack_details(data)["cells"]] == loaded


def test_compact_page_preserves_pixels_and_rejects_trailing_and_truncated_frames():
    import random
    import zlib
    from kraken_core.frame_matrix.transport import COMPACT_MAGIC, compact_raster_page, expand_raster_page, zstd

    if zstd is None:
        pytest.skip("Optional Zstandard module unavailable")
    pixels = random.Random(3).randbytes(180 * 180)
    cells = [
        {"x": x, "y": 1, "asset_sha256": str(x) * 64, "pixel_mode": "L", "preview_bytes": zlib.compress(pixels)}
        for x in range(1, 9)
    ]
    original = pack_details({"cells": cells, "raster_revision": "rev"})
    compressed = compact_raster_page(original)
    assert compressed.startswith(COMPACT_MAGIC)
    assert len(compressed) < len(original) // 2
    for packet in (original, compressed):
        images, _ = _load_page((0, 0), lambda *_: packet, False)
        for _, image in images.values():
            assert image.constBits().asstring(image.sizeInBytes()) == pixels
    from kraken_core.frame_matrix.qt_parts.raster_pages import RasterPages

    raster = RasterPages()
    try:
        page = _load_page((0, 0), lambda *_: compressed, True, background=True)
        raster._remember_page((0, 0), page)
        assert raster.image(3, 1, expand=False) is None
        assert raster.image(3, 1)[1].constBits().asstring(len(pixels)) == pixels
        assert raster.image(4, 1, expand=False)[1].constBits().asstring(len(pixels)) == pixels
    finally:
        raster.close()
    for bad in (compressed[:-1], compressed + b"extra"):
        with pytest.raises(ValueError):
            expand_raster_page(bad)


def test_overlapping_matrix_streams_share_only_the_project_barrier(monkeypatch):
    import asyncio
    from contextlib import contextmanager
    import anyio
    from kraken_server import project_deletion as deletion

    events = []

    @contextmanager
    def guard(_engine, project):
        events.append(("open", project))
        try:
            yield
        finally:
            events.append(("close", project))

    monkeypatch.setattr(deletion, "operation", guard)

    async def exercise():
        middleware = object.__new__(deletion.ProjectOperationMiddleware)
        middleware.engine = object()
        middleware._readers = {}
        middleware._barrier_slots = anyio.CapacityLimiter(2)
        release = asyncio.Event()
        ready = asyncio.Event()

        async def second():
            async with middleware._barrier("a", share=True):
                ready.set()
                await release.wait()

        async with middleware._barrier("a", share=True):
            task = asyncio.create_task(second())
            await ready.wait()
            async with middleware._barrier("b", share=True):
                assert events == [("open", "a"), ("open", "b")]
        assert events[-1] == ("close", "b")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events[-1] == ("close", "a")
        assert not middleware._readers
        assert middleware._barrier_slots.borrowed_tokens == 0

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("color", "mode"),
    [
        ((17, 17, 17, 255), "L"),
        ((12, 84, 128, 255), "RGBA"),
        ((17, 17, 17, 31), "RGBA"),
    ],
)
def test_spatial_packet_is_pixel_exact_with_color_and_alpha(tmp_path, color, mode):
    stream = BytesIO()
    Image.new("RGBA", (180, 180), color).save(stream, "PNG")
    png = stream.getvalue()
    cell = {"x": 1, "y": 1, "asset_sha256": "f" * 64}
    pyramid = PreparedTilePyramid(tmp_path, lambda: ("1", 1, 1, (cell,)), lambda _: png)
    pyramid.build_now()
    pyramid.frame_tile = lambda _: png
    packet = pyramid.raster_page(0, 0, lambda _: png, read_pixels=pyramid.frame_pixels)
    assert unpack_details(packet)["cells"][0]["pixel_mode"] == mode
    result, mapped = _load_page((0, 0), lambda *_: packet, True)
    assert mapped
    assert result[1, 1][1].pixelColor(153, 15).getRgb() == color


def test_window_cache_preserves_revision_and_isolates_database_snapshots():
    from kraken_server.matrix_viewport_cache import MatrixViewportCache

    calls = []
    stamp = "one"

    def load(project, **options):
        calls.append((project, options))
        return {"revision": "latest-even-if-not-displayed", "cells": [{"x": 1, "y": 1}]}

    cache = MatrixViewportCache(max_cells=2)
    query = {"lod": 0, "layer_id": "m1", "x1": 1, "x2": 2, "y1": 1, "y2": 1}
    first = cache.read("p", query, lambda: stamp, load)
    assert cache.read("p", query, lambda: stamp, load) == first
    assert len(calls) == 1
    stamp = "two"
    assert cache.read("p", query, lambda: stamp, load) == first
    assert len(calls) == 2
    cache.read("p", query | {"layer_id": "m2"}, lambda: stamp, load)
    cache.read("p", query, lambda: stamp, load)
    assert len(calls) == 4


def test_database_write_during_window_load_cannot_populate_cache():
    from kraken_server.matrix_viewport_cache import MatrixViewportCache

    cache = MatrixViewportCache()
    query = {"lod": 0, "layer_id": "layer", "x1": 1, "x2": 1, "y1": 1, "y2": 1}
    stamps = iter(("old", "new", "old", "old"))
    for value in ("first", "second"):
        assert cache.read("p", query, lambda: next(stamps), lambda *_args, value=value, **_kw: value) == value


def test_jump_and_zoom_paint_staged_pixels_before_metadata():
    from PyQt6.QtWidgets import QApplication

    from kraken_core.frame_matrix.qt import FrameMatrixWidget

    app = QApplication.instance() or QApplication([])
    view = FrameMatrixWidget(100, 100)
    view.resize(480, 320)
    view.show()
    try:
        x, y = 77, 64
        point = (x - 1) // 8, (y - 1) // 8
        picture = BytesIO()
        color = (155, 53, 17, 255)
        Image.new("RGBA", (180, 180), color).save(picture, "PNG")
        packet = pack_details(
            {"cells": [{"x": x, "y": y, "asset_sha256": "1" * 64, "preview_bytes": picture.getvalue()}]}
        )
        images, _ = _load_page(point, lambda *_: packet, True)
        view._raster_pages.pages[point] = images
        view.set_zoom_factor(4)
        view.center_on_frame(x, y)
        app.processEvents()

        def sample():
            center = view.mapFromScene(view.scene_rect_for_frame(x, y).center())
            return view.viewport().grab().toImage().pixelColor(center).getRgb()

        assert sample() == color
        view._start_zoom_animation(view.viewport().rect().center(), 0.65)
        app.processEvents()
        assert view._zoom_animating
        assert sample() == color
    finally:
        view.close()


def test_index_detects_removed_frames_even_with_unchanged_newest_timestamp(tmp_path):
    cells = [{"x": 9, "y": 1, "asset_sha256": "a" * 64}, {"x": 1, "y": 1, "asset_sha256": "b" * 64}]
    pyramid = PreparedTilePyramid(tmp_path, lambda: ("same", 10, 3, cells), lambda _: None)
    first = pyramid.raster_revisions("one")
    cells.pop(0)
    second = pyramid.raster_revisions("two")
    assert set(first) == {(0, 0), (1, 0)}
    assert second == {(0, 0): first[0, 0]}
    assert unpack_details(pyramid.raster_page(1, 0, lambda _: pytest.fail("old frame read")))["cells"] == []


def test_reopened_store_serves_only_the_revision_in_the_authorized_index(tmp_path):
    from kraken_core.frame_matrix.adapters.sqlite import ShardedSQLiteThumbnailStore
    from kraken_core.frame_matrix.cache import ThumbnailCacheCoordinator
    from kraken_core.frame_matrix.storage import StoreNamespace, ThumbnailKey

    image = BytesIO()
    Image.new("L", (180, 180), 21).save(image, "PNG")
    packet = pack_details(
        {
            "cells": [{"x": 1, "y": 1, "asset_sha256": "f" * 64, "preview_bytes": image.getvalue()}],
            "raster_revision": "current",
        }
    )

    def opened():
        store = ShardedSQLiteThumbnailStore(tmp_path / "tiles")
        store.open(StoreNamespace("matrix", "project"))
        return ThumbnailCacheCoordinator(store)

    cache = opened()
    try:
        _load_page((0, 0), lambda *_: packet, True, cache, "current", cache.generation)
        key = ThumbnailKey("raster-page-v1", "current", 0, 180, 180, "raster")
        cache.request(key, lambda: packet).result(timeout=5)
    finally:
        cache.close()
    cache = opened()
    try:
        decoded, _ = _load_page(
            (0, 0), lambda *_: pytest.fail("network read on reopen"), True, cache, "current", cache.generation
        )
        assert decoded[1, 1][1].pixelColor(9, 9).red() == 21
        assert _load_page((0, 0), lambda *_: None, True, cache, "new", cache.generation) is None
    finally:
        cache.close()


def test_raster_disk_hit_is_independent_of_inflight_network():
    from concurrent.futures import Future

    from kraken_core.frame_matrix.qt_parts.raster_pages import _NOT_ON_DISK, RasterPages

    raster = RasterPages()
    png = BytesIO()
    Image.new("L", (180, 180), 93).save(png, "PNG")
    packet = pack_details({"cells": [{"x": 81, "y": 1, "asset_sha256": "a" * 64, "preview_bytes": png.getvalue()}]})
    try:
        raster.reader = lambda *_: pytest.fail("Cached foreground page waited on the network")
        raster.cache = SimpleNamespace(generation=1, get=lambda _: SimpleNamespace(payload=packet))
        raster.revisions = {(10, 0): "current"}
        for page in ((1, 0), (2, 0), (3, 0)):
            raster.pending[page] = Future()
        raster.wanted = ((10, 0),)
        raster.visible = set(raster.wanted)
        raster._start()
        assert raster.pending[10, 0].result(timeout=3) is not _NOT_ON_DISK
        raster.poll(pytest.fail)
        assert raster.image(81, 1)[1].pixelColor(20, 30).red() == 93
    finally:
        raster.close()


def test_transient_index_timeout_preserves_the_raster_path():
    from concurrent.futures import Future

    from kraken_core.frame_matrix.qt_parts.raster_pages import RasterPages

    raster = RasterPages()
    try:
        raster.index_future = Future()
        raster.index_future.set_exception(TimeoutError("network busy"))
        raster.poll(pytest.fail)
        assert not raster.disabled
        assert raster.index_retry_at > 0
    finally:
        raster.close()


def test_raster_stream_handles_split_headers_and_rejects_partial_or_wrong_pages():
    from kraken_core.frame_matrix.transport import iter_raster_packets, raster_packet

    pages = ((4, 1), (3, 2))
    wire = raster_packet(pages[0], b"first") + raster_packet(pages[1], b"second")
    assert list(iter_raster_packets((bytes([b]) for b in wire), pages)) == list(
        zip(pages, (b"first", b"second"), strict=True)
    )
    for invalid in (wire[:-1], wire + b"x", raster_packet(pages[1], b"one") * 2):
        with pytest.raises(ValueError):
            list(iter_raster_packets((invalid,), pages))


def test_server_raster_batch_requires_project_access_and_bounds():
    from fastapi.testclient import TestClient

    from kraken_server.app import create_app

    class Backend:
        def project_roles(self, project_id, _principal):
            return {"roles": ["viewer"] if project_id == "allowed" else []}

        def matrix_raster_pages(self, _project, _layer, _reps, pages):
            from kraken_core.frame_matrix.transport import raster_packet

            return iter(raster_packet(page, b"test") for page in pages)

        def matrix_raster_window(self, _project, _layer, _reps, masks):
            assert masks == {(0, 0): 1}
            return b"visible"

    from kraken_server.interface.session import SessionPrincipal

    app = create_app(services=Backend(), session_resolver=lambda _: SessionPrincipal("reader", "local", "token"))
    with TestClient(app) as client:
        url = "/api/v1/projects/allowed/matrix-raster-pages"
        params = [("layer_id", "m"), ("page", "2,1"), ("page", "0,0")]
        assert client.get(url, params=params).status_code == 401
        headers = {"Authorization": "Bearer reader"}
        assert client.get(url.replace("allowed", "denied"), params=params, headers=headers).status_code == 403
        result = client.get(url, params=params, headers=headers)
        assert result.status_code == 200
        from kraken_core.frame_matrix.transport import iter_raster_packets

        assert list(iter_raster_packets([result.content], ((2, 1), (0, 0)))) == [((2, 1), b"test"), ((0, 0), b"test")]
        assert client.get(url, params=[("layer_id", "m"), ("page", "-1,0")], headers=headers).status_code in (400, 422)
        window = url.replace("raster-pages", "raster-window")
        params = [("layer_id", "m"), ("page", "0,0,1")]
        assert client.get(window, params=params).status_code == 401
        assert client.get(window.replace("allowed", "denied"), params=params, headers=headers).status_code == 403
        assert client.get(window, params=params, headers=headers).content == b"visible"
        for invalid in [
            [("page", "0,0,0")],
            [("page", "0,0,1"), ("page", "0,0,1")],
            [("page", f"0,{i},ffffffffffffffff") for i in range(5)],
        ]:
            assert client.get(window, params=[("layer_id", "m"), *invalid], headers=headers).status_code == 422


def test_filtered_pyramid_uses_prepared_layer_pixels_without_reopening_originals(tmp_path):
    png = BytesIO()
    Image.new("L", (180, 180), 88).save(png, "PNG")
    digest = "a" * 64
    cell = {"x": 1, "y": 1, "asset_sha256": digest}

    def index():
        return "1", 1, 1, (cell,)

    source = PreparedTilePyramid(tmp_path / "base", index, lambda _: png.getvalue())
    source.prepare_frame_preview(digest)
    source._read_image = lambda _: pytest.fail("immutable preview was already prepared")
    filtered = PreparedTilePyramid(tmp_path / "view", index, source._read_image, shared_previews=source)
    filtered.build_now()
    with Image.open(BytesIO(filtered.read(x1=1, y1=1, x2=1, y2=1, orientation="y_down"))) as result:
        assert result.getpixel((50, 50)) == (88, 88, 88, 255)
    assert not filtered._preview_path(digest).exists()


@pytest.mark.parametrize("orientation", ["y_down", "y_up"])
def test_native_zoom_keeps_top_and_bottom_of_frame_and_live_overlay(orientation):
    from PyQt6.QtCore import QPointF, QRectF
    from PyQt6.QtGui import QColor, QImage, QPainter
    from PyQt6.QtWidgets import QApplication

    from kraken_core.frame_matrix.qt import FrameMatrixWidget

    class Overlay:
        color = QColor("blue")

        def render(self, item, context):
            if (item.x, item.y) == (5, 5):
                center = context["rect"].center()
                context["painter"].fillRect(QRectF(center.x() - 3, center.y() - 3, 6, 6), self.color)

    app = QApplication.instance() or QApplication([])
    view = FrameMatrixWidget(10, 10, orientation)
    overlay = Overlay()
    view.register_layer_renderer(overlay)
    view.resize(480, 320)
    view.show()
    try:
        image = QImage(180, 180, QImage.Format.Format_RGB32)
        image.fill(QColor("red"))
        painter = QPainter(image)
        painter.fillRect(0, 90, 180, 90, QColor("green"))
        painter.end()
        for x in range(1, 11):
            for y in range(1, 11):
                view._raster_pages.pages.setdefault(((x - 1) // 8, (y - 1) // 8), {})[x, y] = ("test", image)
        view.set_zoom_factor(4)
        view.center_on_frame(5, 5)
        app.processEvents()
        view._start_zoom_animation(view.viewport().rect().center(), 0.65)
        assert view._zoom_raster is not None
        overlay.color = QColor("magenta")
        rendered = view.viewport().grab().toImage()
        rect = view.scene_rect_for_frame(5, 5)
        for fraction, expected in ((0.4, "red"), (0.5, "magenta"), (0.75, "green")):
            sample_x = rect.center().x() if fraction == 0.5 else rect.x() + 0.87 * rect.width()
            pt = view.mapFromScene(QPointF(sample_x, rect.y() + rect.height() * fraction))
            assert rendered.pixelColor(pt).getRgb() == QColor(expected).getRgb(), (fraction, pt, expected)
    finally:
        view.close()


def test_sparse_index_can_stage_a_hundred_thousand_frames_in_one_row():
    from kraken_core.frame_matrix.qt_parts.raster_pages import RasterPages

    pages = RasterPages()
    try:
        pages.columns, pages.rows = 12500, 1
        pages._order_background_pages((1, 0))
        assert pages.scan_length == 0
        pages.revisions = {(x, 0): str(x) for x in range(12500)}
        pages._order_background_pages((1, 0), force=True)
        assert pages.scan_length == len(pages.scan_order) == 12500
        order = pages.scan_order
        pages._order_background_pages((10000, 0))
        assert pages.scan_order is order
    finally:
        pages.close()


def test_digest_uses_resident_page_index_without_decoding_pixels(monkeypatch):
    from mmap import mmap

    from PyQt6.QtGui import QImage

    from kraken_core.frame_matrix.qt_parts.raster_pages import RasterPages, _PackedPage

    pages = RasterPages()
    digest = "a" * 64
    try:
        with mmap(-1, 32_400) as pixels:
            page = _PackedPage(pixels, {(9, 1): (digest, 0, 32_400, 180, QImage.Format.Format_Grayscale8)}, 32_400)
            pages.pages[1, 0] = page
            monkeypatch.setattr(page, "decode", lambda: pytest.fail("expanded a page to read its digest"))
            assert pages.digest(9, 1) == digest
            assert pages.digest(10, 1) is None
            assert not pages.recent_pixels
    finally:
        pages.close()
