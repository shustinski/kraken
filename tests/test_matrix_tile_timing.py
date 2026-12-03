from __future__ import annotations

import io

import pytest
from PIL import Image

from kraken_core.frame_matrix import profiling
from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady, PreparedTilePyramid


def _enable(tmp_path, monkeypatch, *, log_file: str | None = None) -> None:
    monkeypatch.setattr(profiling, "_config", None)
    monkeypatch.setattr(profiling, "_handler", None)
    (tmp_path / "kraken.ini").write_text(
        "[profiling]\nenabled = false\nmatrix_tile_timing = true\n", encoding="utf-8"
    )
    profiling.configure(tmp_path, log_file=log_file)


def _png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 0, 0)).save(output, "PNG")
    return output.getvalue()


def test_timing_writes_one_line_per_event(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)

    profiling.timing("matrix_tile_timing", "tile_call", side="client", result="ready", ms=12.3456)

    lines = (tmp_path / "profiling.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("[matrix_tile_timing] at=")
    assert "event=tile_call side=client result=ready ms=12.346" in lines[0]


def test_timing_is_silent_when_the_kind_is_off(tmp_path, monkeypatch):
    monkeypatch.setattr(profiling, "_config", None)
    (tmp_path / "kraken.ini").write_text("[profiling]\nenabled = false\n", encoding="utf-8")
    profiling.configure(tmp_path)

    profiling.timing("matrix_tile_timing", "tile_call", ms=1.0)

    assert not (tmp_path / "profiling.log").exists()


def test_server_log_file_override(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch, log_file="profiling-server.log")

    profiling.timing("matrix_tile_timing", "tile_read", side="server")

    assert (tmp_path / "profiling-server.log").is_file()
    assert not (tmp_path / "profiling.log").exists()


def test_urgent_tile_reports_queue_wait_and_source_reads(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    cells = ({"x": 1, "y": 1, "asset_sha256": "aa11"}, {"x": 2, "y": 1, "asset_sha256": "bb22"})
    pyramid = PreparedTilePyramid(tmp_path / "pyramid", lambda: ("rev", 16, 16, cells), lambda _cell: _png())
    pyramid.build_now()

    with pytest.raises(MatrixTileNotReady):
        pyramid.read(x1=1, y1=1, x2=2, y2=1, orientation="y_down")
    pyramid.build_now()

    lines = [
        line
        for line in (tmp_path / "profiling.log").read_text(encoding="utf-8").splitlines()
        if "event=urgent_tile" in line
    ]
    assert len(lines) == 1
    line = lines[0]
    assert "rect=1:1:2:1" in line
    assert "queue_wait_ms=" in line
    assert "frames=2" in line
    # Previews were stored by the full build, so the urgent tile reads none from the source.
    assert "previews_cached=2" in line
    assert "previews_read=0" in line
    assert "already_on_disk=False" in line


def test_server_times_tile_requests_end_to_end(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kraken_server.interface.http.tile_timing import register_tile_timing

    _enable(tmp_path, monkeypatch, log_file="profiling-server.log")
    app = FastAPI()
    register_tile_timing(app)

    @app.get("/api/v1/projects/p/viewport-mosaic")
    def tile() -> dict[str, str]:
        return {}

    @app.get("/api/v1/other")
    def other() -> dict[str, str]:
        return {}

    client = TestClient(app)
    client.get("/api/v1/projects/p/viewport-mosaic?x1=1&y1=2&x2=3&y2=4")
    client.get("/api/v1/other")

    lines = (tmp_path / "profiling-server.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "event=http_request side=server rect=1:2:3:4 status=200 ms=" in lines[0]


def test_new_detail_finishes_during_an_in_progress_overview(tmp_path):
    writes = []
    cells = tuple({"x": x, "y": 1, "asset_sha256": f"{x:064x}"} for x in range(1, 17))

    def read_image(cell):
        if cell["x"] == 1:
            pyramid._urgent.put(("y_down", 16, 1, 16, 1))
        writes.append(cell["x"])
        return _png()

    pyramid = PreparedTilePyramid(tmp_path / "tiles", lambda: ("v", 16, 1, cells), read_image)
    pyramid.build_now()
    assert writes[:2] == [1, 16]
    assert sorted(writes) == list(range(1, 17))


def test_new_same_size_tile_precedes_old_queue_and_retries_do_not_jump_ahead(tmp_path):
    pyramid = PreparedTilePyramid(tmp_path, lambda: ("v", 70, 70, ()), lambda _: None)
    order = []
    pyramid._write_tile = lambda orientation, x1, y1, x2, y2, cells=None: order.append(x1)
    for x in (1, 3, 59, 1):
        pyramid._urgent.put(("y_down", x, 1, x + 1, 2))
    pyramid._drain_urgent()
    assert order == [59, 3, 1]


def test_existing_256px_preview_builds_smaller_tile_without_reopening_original(tmp_path):
    digest = "ab" * 32
    def unavailable(_cell):
        raise AssertionError("source was already cached at higher resolution")

    p = PreparedTilePyramid(tmp_path, lambda: ("v", 1, 1, ({"x": 1, "y": 1, "asset_sha256": digest},)), unavailable)
    legacy = tmp_path / "previews-256" / "ab" / digest
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(_png())
    p.build_now()
    assert p._preview_path(digest).is_file()
    with Image.open(io.BytesIO(p.read(x1=1, y1=1, x2=1, y2=1, orientation="y_down"))) as image:
        assert image.size == (180, 180)
        assert image.getpixel((90, 90)) == (200, 0, 0, 255)


def test_concurrent_frame_tiles_read_original_once_without_layer_index(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    gate = Barrier(4)
    reads = []
    output = io.BytesIO()
    Image.new("RGB", (360, 180), "red").save(output, "PNG")

    def read_image(cell):
        reads.append(cell["asset_sha256"])
        return output.getvalue()

    def no_index():
        pytest.fail("a visible frame should not require the full layer index")

    pyramid = PreparedTilePyramid(tmp_path, no_index, read_image)
    cell = {"asset_sha256": "ab" * 32, "x": 5, "y": 3}

    def request(_):
        gate.wait()
        return pyramid.frame_tile(cell)

    with ThreadPoolExecutor(4) as pool:
        tiles = list(pool.map(request, range(4)))
    assert reads == [cell["asset_sha256"]]
    assert len(set(tiles)) == 1
    with Image.open(io.BytesIO(tiles[0])) as tile:
        assert tile.size == (180, 180)
        assert tile.getpixel((0, 0))[3] == 0
        assert tile.getpixel((90, 90)) == (255, 0, 0, 255)


def test_shared_windows_profile_log_continues_after_rotation_conflict(tmp_path, monkeypatch):
    import logging
    import os

    log = tmp_path / "profiling-server.log"
    log.write_text("occupied", encoding="utf-8")
    handler = profiling._ProfileFileHandler(log, maxBytes=5, backupCount=1, encoding="utf-8", delay=True)

    def busy(_source, _target):
        error = PermissionError("another process holds the log")
        error.winerror = 32
        raise error

    monkeypatch.setattr(handler, "rotate", busy)
    try:
        handler.handle(logging.makeLogRecord({"msg": "next"}))
    finally:
        handler.close()
    assert log.read_text(encoding="utf-8") == "occupied"
    assert log.with_stem(f"profiling-server.{os.getpid()}").read_text(encoding="utf-8").strip() == "next"


@pytest.mark.parametrize("upload", ["stream", "registered"])
def test_import_and_image_update_prepare_filtered_detail_before_first_view(tmp_path, monkeypatch, upload):
    import base64
    from dataclasses import replace
    from pathlib import Path
    from hashlib import sha256

    from kraken_core.frame_matrix.prepared_tiles import tile_build_scope
    from test_server_workspace_inputs_parts.server_layer import _server_layer

    server, _, _, project, layer, binding, rep, context = _server_layer(tmp_path)
    pid, lid, rid = map(str, (project.id, layer.id, rep.id))
    server.materialize_representation_inputs(pid, lid, rid, context)
    pyramid = server._prepared_pyramid(pid, lid, ())
    digest = sha256((Path(binding.image_directory) / "0000.jpg").read_bytes()).hexdigest()
    assert pyramid._preview_path(digest).is_file()
    pyramid._preview_path(digest).unlink()
    server.materialize_representation_inputs(pid, lid, rid, context)
    assert pyramid._preview_path(digest).is_file()

    series = server.projections.list_artifact_series(project.id, layer_id=layer.id, representation_id=rep.id)[0]
    version = server.projections.get_active_artifact_version(series.id)
    data = _png()
    params = dict(filename="changed.png", media_type="image/png", parent_version_id=str(version.id),
                  parameters=dict(version.parameters))
    revision = server.artifact_stream_revision(pid, str(series.id))
    update = replace(context, idempotency_key="new-image", expected_revision=revision)
    if upload == "stream":
        server.add_managed_artifact_version(pid, str(series.id), params, [data], update)
    else:
        stored = server.uow_factory.blobs.put(data)
        params.update(sha256=stored.blob.sha256, size_bytes=len(data))
        server.register_managed_artifact_upload(pid, str(series.id), params, update)
    assert pyramid._preview_path(sha256(data).hexdigest()).is_file()

    def disallow_original_read(*args):
        pytest.fail("Opening an imported or updated frame reread the original")

    monkeypatch.setattr(server.uow_factory.blobs, "read", disallow_original_read)
    with tile_build_scope():
        view = server.matrix_detail_viewport(pid, layer_id=lid, representation_ids=(rid,),
                                            x1=1, y1=1, x2=2, y2=2, lod=0, include_missing=False)
    assert len(view["cells"]) == 2
    assert {cell["asset_sha256"] for cell in view["cells"]} == {digest, sha256(data).hexdigest()}
    for cell in view["cells"]:
        with Image.open(io.BytesIO(base64.b64decode(cell["preview_png"]))) as image:
            assert image.size == (180, 180)
            if cell["asset_sha256"] == sha256(data).hexdigest():
                assert image.convert("RGB").getpixel((90, 90)) == (200, 0, 0)


def test_compact_background_index_preserves_order_and_defers_inherited_coordinates():
    from datetime import UTC, datetime
    from types import SimpleNamespace
    from uuid import uuid4

    import sqlalchemy as sa
    from kraken_manager.domain.project import RepresentationKind
    from kraken_manager.infrastructure.postgres.projection_store import PostgresProjectionStore

    engine = sa.create_engine("sqlite://")
    store = PostgresProjectionStore(engine)
    store.current.create(engine)
    project, layer, img1, img2, vectors = (str(uuid4()) for _ in range(5))
    reps = {rep: SimpleNamespace(kind=kind) for rep, kind in (
        (img2, RepresentationKind.IMAGE), (img1, RepresentationKind.IMAGE), (vectors, RepresentationKind.VECTOR)
    )}
    rows = []
    for order, rep, date in [(1, img1, "2026-01-01"), (2, img2, "2026-01-02"), (3, vectors, "2026-01-03")]:
        series_id, version_id = str(uuid4()), str(uuid4())
        common = dict(project_id=project, layer_id=layer, revision=1, archived=False, sort_order=order,
                      updated_at=datetime.now(UTC))
        rows.append(dict(common, kind="artifact_series", entity_id=series_id, parent_id=None, frame_id=str(uuid4()),
                         active=False, payload={"representation_id": rep}))
        rows.append(dict(common, kind="artifact_version", entity_id=version_id, parent_id=series_id, frame_id=None,
                         active=True, payload={"parameters": {"x": 1, "y": 2}, "created_at": date,
                                               "blob": {"sha256": rep}, "parent_version_id": None}))
    try:
        with engine.begin() as connection:
            connection.execute(store.current.insert(), rows)
        assert store.matrix_tile_index(project, layer, reps, 2, 2) == (
            "2026-01-03", ({"x": 1, "y": 2, "asset_sha256": img1},)
        )
        with engine.begin() as connection:
            connection.execute(store.current.update().where(store.current.c.entity_id == version_id).values(
                payload={**rows[-1]["payload"], "parameters": {"x": "1", "y": 2}, "parent_version_id": rows[1]["entity_id"]}
            ))
        assert store.matrix_tile_index(project, layer, reps, 2, 2) is None
    finally:
        engine.dispose()


@pytest.mark.parametrize("transparent", [False, True])
def test_rgb_preview_preserves_every_pixel_and_transparency(transparent):
    from kraken_core.frame_matrix.prepared_tiles import preview_png

    for color in ((75, 75, 75), (75, 75, 76)):
        source = Image.new("RGB", (180, 180), "white")
        source.putpixel((90, 90), color)
        buf = io.BytesIO()
        source.save(buf, "PNG", **({"transparency": color} if transparent else {}))
        with Image.open(io.BytesIO(buf.getvalue())) as before, Image.open(io.BytesIO(preview_png(buf.getvalue()))) as after:
            assert after.convert("RGBA").tobytes() == before.convert("RGBA").tobytes()
            assert (after.mode == "L") == (not transparent and color == (75, 75, 75))


def test_detail_cache_reuses_final_png_across_requests(tmp_path, monkeypatch):
    digest = "ab" * 32
    pyramid = PreparedTilePyramid(tmp_path, lambda: ("rev", 1, 1, ()), lambda cell: _png())
    cell = {"x": 1, "y": 1, "asset_sha256": digest}
    expected = pyramid.frame_tile(cell)
    assert expected

    def unavailable(*args):
        pytest.fail("a resident detail tile touched the file cache")

    monkeypatch.setattr(pyramid, "_preview_path", unavailable)
    assert pyramid.frame_tile({**cell, "x": 2}) == expected


def test_mosaic_cache_enforces_byte_budget_on_replacement():
    from kraken_core.frame_matrix.mosaic import MosaicCache

    cache = MosaicCache(limit=3, max_bytes=5)
    cache.put(("a",), b"12")
    cache.put(("b",), b"34")
    assert cache.get(("a",)) == b"12"
    cache.put(("c",), b"567")
    assert cache.get(("b",)) is None
    cache.put(("c",), b"x")
    cache.put(("d",), b"y")
    assert cache.get(("a",)) == b"12"


@pytest.mark.parametrize("warm_at_import", [True, False])
def test_persisted_rgba_detail_is_ready_to_send_after_restart(tmp_path, monkeypatch, warm_at_import):
    from kraken_core.frame_matrix.mosaic import compose_mosaic

    digest = "cd" * 32
    cell = {"asset_sha256": digest, "x": 1, "y": 1}
    buf = io.BytesIO()
    Image.new("RGBA", (90, 180), (10, 30, 50, 123)).save(buf, "PNG")
    expected = compose_mosaic(width_cells=1, height_cells=1, images={(0, 0): buf.getvalue()})

    def forbidden(*args):
        pytest.fail("serving a final tile reopened a source or recomposed its pixels")

    writer = PreparedTilePyramid(tmp_path, forbidden, forbidden)
    # Simulate an existing installation with only an intermediate preview.
    path = writer._preview_path(digest)
    path.parent.mkdir(parents=True)
    path.write_bytes(buf.getvalue())
    if warm_at_import:
        writer.prepare_frame_preview(digest)
    else:
        assert writer.frame_tile(cell) == expected

    reader = PreparedTilePyramid(tmp_path, forbidden, forbidden)
    monkeypatch.setattr(reader, "_build_frame_tile", forbidden)
    monkeypatch.setattr(Image, "open", forbidden)
    assert reader.frame_tile(cell) == expected


def test_final_opaque_png_persists_without_hard_link_support(tmp_path, monkeypatch):
    import os
    from hashlib import sha256

    original = io.BytesIO()
    Image.new("RGB", (180, 180), (10, 20, 30)).save(original, "PNG")
    payload = original.getvalue()
    digest = sha256(payload).hexdigest()

    def no_links(*args):
        raise OSError("cache filesystem does not support hard links")

    monkeypatch.setattr(os, "link", no_links)
    writer = PreparedTilePyramid(tmp_path, lambda: None, lambda _: payload)
    writer.prepare_frame_preview(digest)
    expected = writer._preview_path(digest).read_bytes()
    reader = PreparedTilePyramid(tmp_path, lambda: None, lambda _: pytest.fail("unexpected original read"))
    monkeypatch.setattr(reader, "_build_frame_tile", lambda *args: pytest.fail("unexpected rebuild"))
    assert reader.frame_tile({"asset_sha256": digest}) == expected
