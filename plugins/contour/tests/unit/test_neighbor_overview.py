from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QImage

from contour.domain import PolygonData
from contour.graphics.editor_view import PolygonEditorView


def _frames(count=1024):
    image = QImage(16, 16, QImage.Format.Format_RGB32)
    image.fill(0xFF884422)
    via = PolygonData(
        id=1,
        points=[(200, 200), (300, 200), (300, 300), (200, 300)],
        category="via",
        shape_hint="box",
        bbox=(200, 200, 101, 101),
    )
    return [(i % 32, i // 32, image, f"{i}.png", [via], (512, 512)) for i in range(1, count)]


@pytest.mark.parametrize("offset", [0, -16])
def test_whole_field_overview_bounds_items_and_preserves_frame_hits(qtbot, offset):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.resize(1000, 800)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    view.resetTransform()
    view.scale(0.02, 0.02)
    frames = [
        (column + offset, row + offset, *rest)
        for column, row, *rest in _frames()
        if (column + offset, row + offset) != (0, 0)
    ]
    view.set_neighbor_frames(frames, 0.35)
    scene = view._editor_scene
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    assert len(scene._neighbor_frame_items) <= 32
    assert len(scene._neighbor_frame_bounds) == len(frames)
    expected_bounds = scene.sceneRect()
    scene._update_scene_rect()
    assert scene.sceneRect() == expected_bounds
    for column, row, _, path, *_ in frames:
        assert scene.neighbor_frame_path_at(QPointF(column * 512 + 256, row * 512 + 256)) == path
    view.close()


def test_overview_incremental_image_update_and_zoom_transition(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    view.resetTransform()
    view.scale(0.02, 0.02)
    frames = _frames()
    view.set_neighbor_frames(frames, 0.35)
    scene = view._editor_scene
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    original = list(scene._neighbor_frame_items)
    view.set_neighbor_frames(frames, 0.35)
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    assert list(scene._neighbor_frame_items) == original
    image = QImage(16, 16, QImage.Format.Format_RGB32)
    image.fill(0xFF223388)
    frames[0] = (*frames[0][:2], image, *frames[0][3:])
    view.set_neighbor_frames(frames, 0.35)
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    assert list(scene._neighbor_frame_items) == original
    assert len(scene._neighbor_frame_bounds) == len(frames)
    # Return to native size to check the transition from overview tiles to individual frame items.
    view.resetTransform()
    view.set_neighbor_frames(frames[:64], 0.35)
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    assert len(scene._neighbor_frame_items) == 128
    view.close()


def test_overview_opacity_incremental_content_and_removal(qtbot, monkeypatch):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    view.resetTransform()
    view.scale(0.02, 0.02)
    frames = _frames()
    view.set_neighbor_frames(frames, 0.35)
    scene = view._editor_scene
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    tile = scene._neighbor_overview_tiles[0, 0]
    before = tile.images.pixelColor(17, 1)
    assert abs(before.alpha() - 89) <= 1
    assert before.red() > before.blue()
    vector_alpha = tile.vectors.pixelColor(23, 7).alpha()
    assert vector_alpha > 0

    def no_vector_rebuild(*args):
        raise AssertionError("Image precision change must reuse vector raster")

    monkeypatch.setattr(scene, "_neighbor_overview_vectors", no_vector_rebuild)
    image = QImage(32, 32, QImage.Format.Format_RGB32)
    image.fill(0xFF223388)
    frames[0] = (*frames[0][:2], image, *frames[0][3:])
    view.set_neighbor_frames(frames, 0.35)
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    after = tile.images.pixelColor(17, 1)
    assert abs(after.alpha() - 89) <= 1
    assert after.blue() > after.red()
    assert tile.vectors.pixelColor(23, 7).alpha() == vector_alpha
    view.set_neighbor_frames(frames[1:], 0.35)
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    assert tile.images.pixelColor(17, 1).alpha() == 0
    assert tile.vectors.pixelColor(23, 7).alpha() == 0
    assert tile.images.pixelColor(33, 1).alpha() > 0
    view.close()


def test_overview_overlap_preserves_alpha_and_hit_mapping(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    view.resetTransform()
    view.scale(0.02, 0.02)
    image = QImage(16, 16, QImage.Format.Format_RGB32)
    image.fill(0xFF884422)
    frames = [(i, 0, image, f"{i}.png", [], (512, 512)) for i in range(1, 65)]
    view.set_neighbor_frames(frames, 0.35, 256)
    scene = view._editor_scene
    qtbot.waitUntil(lambda: getattr(scene, "_neighbor_render_iterator", None) is None, timeout=10000)
    tile = scene._neighbor_overview_tiles[0, 0]
    assert abs(tile.images.pixelColor(9, 1).alpha() - 89) <= 1
    assert abs(tile.images.pixelColor(20, 1).alpha() - 147) <= 2
    assert scene.neighbor_frame_path_at(QPointF(680, 50)) == "2.png"
    view.close()


def test_cancelling_overview_render_removes_queued_items(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    view.resetTransform()
    view.scale(0.02, 0.02)
    view.set_neighbor_frames(_frames(1024), 0.35)
    scene = view._editor_scene
    scene.clear_neighbor_frames()
    qtbot.wait(30)
    assert scene._neighbor_render_iterator is None
    assert scene._neighbor_frame_items == []
    assert scene._neighbor_frame_bounds == []
    assert not scene._neighbor_render_timer.isActive()
    view.close()


def test_overview_coalesces_to_latest_request_without_stale_tiles(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    view.resetTransform()
    view.scale(0.02, 0.02)
    frames = _frames()
    view.set_neighbor_frames(frames, 0.35)
    scene = view._editor_scene
    for color in (0xFF223388, 0xFF228844):
        image = QImage(16, 16, QImage.Format.Format_RGB32)
        image.fill(color)
        frames = list(frames)
        frames[0] = (*frames[0][:2], image, *frames[0][3:])
        view.set_neighbor_frames(frames, 0.35)
    qtbot.waitUntil(
        lambda: getattr(scene, "_neighbor_render_iterator", None) is None and not scene._neighbor_render_pending,
        timeout=10000,
    )
    pixel = scene._neighbor_overview_tiles[0, 0].images.pixelColor(17, 1)
    assert pixel.green() > pixel.red() and pixel.green() > pixel.blue()
    assert abs(pixel.alpha() - 89) <= 1
    assert len(scene._neighbor_frame_bounds) == len(frames)
    view.close()
