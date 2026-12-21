from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, QRectF, QSignalBlocker, Qt
from PyQt6.QtGui import QImage, QPixmap, QWheelEvent
from PyQt6.QtWidgets import QApplication

from contour.domain import PolygonData
from contour.graphics.editor_view import PolygonEditorView
from contour.widget_parts.processing_mixin_parts.sync_neighbor_frames import SyncNeighborFramesMixin

pytestmark = pytest.mark.fast


@pytest.mark.parametrize("scenario", ["list", "pan_during_load", "queued", "cached_below"])
def test_follow_keeps_same_field_point_under_cursor(qtbot, monkeypatch, scenario):
    from contour.widget import PolygonExtractionWidget

    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    view = widget.polygon_editor
    view.setParent(None)
    qtbot.addWidget(view)
    view.resize(320, 240)
    view.show()
    paths = ["first.png", "second.png"]
    vertical = scenario == "cached_below"
    widget._workspace.replace_image_selection(paths, is_supported_image=lambda _: True)
    widget._set_image_list_paths(paths)
    source = np.zeros((512, 512), dtype=np.uint8)
    for path in reversed(paths):
        widget._workspace.apply_loaded_frame(path, source_image=source, polygons=[])
    with QSignalBlocker(widget.show_neighbor_frames_checkbox), QSignalBlocker(widget.show_neighbor_vectors_checkbox):
        widget.show_neighbor_frames_checkbox.setChecked(True)
        widget.show_neighbor_vectors_checkbox.setChecked(False)
    with QSignalBlocker(widget.neighbor_columns_spin), QSignalBlocker(widget.neighbor_overlap_spin):
        widget.neighbor_columns_spin.setValue(1 if vertical else 2)
        widget.neighbor_overlap_spin.setValue(32)
    preview = QImage(512, 512, QImage.Format.Format_RGB32)
    preview.fill(0)
    monkeypatch.setattr(widget, "_try_load_neighbor_preview_image", lambda _: preview)
    display_jobs = []
    monkeypatch.setattr(widget._editor_display_thread_pool, "start", display_jobs.append)
    view.set_image(source)
    widget._sync_neighbor_frames()
    view.resetTransform()
    view.scale(2, 2)
    # The second frame starts one step (512 - 32) from the first.
    offset = QPointF(0, 480) if vertical else QPointF(480, 0)
    view.centerOn(offset + QPointF(70, 130))
    pixel = QPoint(125, 90)
    expected = view.mapToScene(pixel) - offset
    if vertical:
        widget._editor_pixmap_cache[(paths[1], "source", "")] = QPixmap.fromImage(preview)
    view._neighbor_frame_follow_timer.stop()
    if scenario == "queued":
        widget._loading_image_path = paths[0]
    view._on_neighbor_frame_follow_timeout()
    if scenario == "queued":
        widget._loading_image_path = None
        widget._drain_pending_frame_load()
    assert widget._workspace.current_image_path == paths[1]
    assert widget._image_list_path_from_proxy_index(widget.image_list.currentIndex()) == paths[1]
    assert bool(display_jobs) != vertical
    if scenario == "pan_during_load":
        qtbot.mousePress(view.viewport(), Qt.MouseButton.MiddleButton, pos=QPoint(198, 65))
        qtbot.mouseMove(view.viewport(), pos=pixel)
        qtbot.mouseRelease(view.viewport(), Qt.MouseButton.MiddleButton, pos=pixel)
        expected += QPointF(36.5, -12.5)
        assert view.mapToScene(pixel) - offset == expected
    for job in display_jobs:
        job.run()
    qtbot.waitUntil(lambda: widget._last_editor_display_path == paths[1])
    assert view.mapToScene(pixel) == expected
    if scenario == "list":
        # A list selection normally starts a second load after 250 ms.
        qtbot.wait(350)
        assert view.mapToScene(pixel) == expected
    assert view.zoom_factor() == 2


def test_neighbor_field_contains_every_frame_without_square_radius_cap(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((100, 100), dtype=np.uint8))
    paths = [f"frame-{index}.png" for index in range(528)]
    applied = []
    host = SimpleNamespace(
        polygon_editor=view,
        _workspace=SimpleNamespace(current_image_path=paths[0]),
        _neighbor_frames_enabled=lambda: True,
        _frame_switch_profile_for_path=lambda path: None,
        _ordered_workspace_image_paths=lambda: paths,
        _image_path_to_index={path: index for index, path in enumerate(paths)},
        neighbor_columns_spin=SimpleNamespace(value=lambda: 24),
        neighbor_overlap_spin=SimpleNamespace(value=lambda: 0),
        _neighbor_grid_size=lambda: 7,
        _neighbor_queued_paths=set(),
        _apply_cached_neighbor_frames=lambda: applied.append(True),
        _neighbor_frame_image=lambda path: object(),
    )
    SyncNeighborFramesMixin._sync_neighbor_frames(host)
    assert len(host._neighbor_frame_specs) == 527
    assert host._neighbor_frame_specs[-1] == (23, 21, paths[-1])
    assert view._editor_scene.navigation_base_rect() == QRectF(0, 0, 2400, 2200)
    assert applied == [True]


def test_follow_reanchor_keeps_neighbor_items_in_place(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((100, 100), dtype=np.uint8))
    image = QImage(32, 32, QImage.Format.Format_RGB32)
    image.fill(0)
    view.set_neighbor_frames([(1, 0, image, "neighbor.png", [], (100, 100))], 0.5)
    scene = view._editor_scene
    assert scene._neighbor_frame_items

    paths = ["current.png", "neighbor.png"]
    host = SimpleNamespace(
        polygon_editor=view,
        _workspace=SimpleNamespace(current_image_path="neighbor.png"),
        _neighbor_frames_enabled=lambda: True,
        _frame_switch_profile_for_path=lambda path: None,
        _ordered_workspace_image_paths=lambda: paths,
        _image_path_to_index={path: index for index, path in enumerate(paths)},
        neighbor_columns_spin=SimpleNamespace(value=lambda: 2),
        neighbor_overlap_spin=SimpleNamespace(value=lambda: 0),
        _neighbor_queued_paths=set(),
        _apply_cached_neighbor_frames=lambda: None,
        _follow_reanchor_in_place=True,
    )
    SyncNeighborFramesMixin._sync_neighbor_frames(host)
    assert scene._neighbor_frame_items
    assert host._follow_reanchor_in_place is False


def test_neighbor_sync_without_reanchor_clears_neighbor_frames(qtbot):
    # Негативный кейс (защита от инверсии Task 1): БЕЗ ``_follow_reanchor_in_place``
    # ``_sync_neighbor_frames`` по-прежнему чистит поле соседей через ``clear_neighbor_frames``.
    # Иначе штатная смена кадра оставила бы на сцене устаревшие кадры-соседи.
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((100, 100), dtype=np.uint8))
    image = QImage(32, 32, QImage.Format.Format_RGB32)
    image.fill(0)
    view.set_neighbor_frames([(1, 0, image, "neighbor.png", [], (100, 100))], 0.5)
    scene = view._editor_scene
    assert scene._neighbor_frame_items

    clear_calls: list[bool] = []
    real_clear = scene.clear_neighbor_frames

    def _spy_clear():
        clear_calls.append(True)
        real_clear()

    monkey_clear = scene.clear_neighbor_frames
    scene.clear_neighbor_frames = _spy_clear  # type: ignore[method-assign]
    try:
        paths = ["current.png", "neighbor.png"]
        host = SimpleNamespace(
            polygon_editor=view,
            _workspace=SimpleNamespace(current_image_path="current.png"),
            _neighbor_frames_enabled=lambda: True,
            _frame_switch_profile_for_path=lambda path: None,
            _ordered_workspace_image_paths=lambda: paths,
            _image_path_to_index={path: index for index, path in enumerate(paths)},
            neighbor_columns_spin=SimpleNamespace(value=lambda: 2),
            neighbor_overlap_spin=SimpleNamespace(value=lambda: 0),
            _neighbor_queued_paths=set(),
            _apply_cached_neighbor_frames=lambda: None,
            _follow_reanchor_in_place=False,
        )
        SyncNeighborFramesMixin._sync_neighbor_frames(host)
    finally:
        scene.clear_neighbor_frames = monkey_clear  # type: ignore[method-assign]

    assert clear_calls == [True]
    assert scene._neighbor_frame_items == []


def test_repeated_neighbor_apply_keeps_unchanged_scene_items(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((100, 100), dtype=np.uint8))
    image = QImage(32, 32, QImage.Format.Format_RGB32)
    image.fill(0)
    frames = [(1, 0, image, "one.png", [], (100, 100))]
    view.set_neighbor_frames(frames, 0.5)
    first = view._editor_scene._neighbor_frame_items[0]
    view.set_neighbor_frames([*frames, (2, 0, image, "two.png", [], (100, 100))], 0.5)
    assert view._editor_scene._neighbor_frame_items[0] is first


def test_distant_neighbor_vectors_use_bounded_raster_items(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    view.scale(0.1, 0.1)
    image = QImage(64, 64, QImage.Format.Format_RGB32)
    image.fill(0)
    polygons = [PolygonData(i, [(i, 0), (i + 1, 0), (i + 1, 10), (i, 10)]) for i in range(64)]
    view.set_neighbor_frames([(1, 0, image, "one.png", polygons, (512, 512))], 0.5)
    assert len(view._editor_scene._neighbor_frame_items) == 2


def test_fit_and_real_wheel_reach_whole_101_by_101_field(qtbot):
    view = PolygonEditorView()
    qtbot.addWidget(view)
    view.resize(1200, 800)
    view.set_image(np.zeros((512, 512), dtype=np.uint8))
    field = QRectF(0, 0, 101 * 512, 101 * 512)
    view._editor_scene._neighbor_field_bounds = field
    view._update_navigation_scene_rect()
    view.show()
    view.fit_to_view()
    visible = view.mapToScene(view.viewport().rect()).boundingRect()
    assert visible.contains(field)
    assert view.zoom_factor() < 0.02
    view.resetTransform()
    view.scale(0.08, 0.08)
    view.centerOn(field.center())
    point = view.viewport().rect().center()
    event = QWheelEvent(
        QPointF(point),
        QPointF(view.viewport().mapToGlobal(point)),
        QPoint(),
        QPoint(0, -2400),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(view.viewport(), event)
    qtbot.waitUntil(lambda: view.zoom_factor() < 0.02 and not view._zoom_animation_timer.isActive())
    assert view.mapToScene(view.viewport().rect()).boundingRect().contains(field)


def test_large_neighbor_preparation_yields_to_qt(qtbot, monkeypatch):
    from time import perf_counter, sleep

    from contour.widget import PolygonExtractionWidget

    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    view = widget.polygon_editor
    view.setParent(None)
    qtbot.addWidget(view)
    view.resize(1200, 800)
    view.set_image(np.zeros((32, 32), dtype=np.uint8))
    paths = [f"frame-{index}.png" for index in range(1000)]
    widget._workspace._current_image_path = paths[0]
    widget._neighbor_sync_image_path = paths[0]
    widget.show_neighbor_frames_checkbox.blockSignals(True)
    widget.show_neighbor_frames_checkbox.setChecked(True)
    widget.show_neighbor_frames_checkbox.blockSignals(False)
    widget._neighbor_frame_specs = [(i % 40, i // 40, paths[i]) for i in range(1, len(paths))]
    view._editor_scene._neighbor_field_bounds = QRectF(0, 0, 40 * 32, 25 * 32)
    view._update_navigation_scene_rect()
    view.show()
    view.fit_to_view()
    image = QImage(32, 32, QImage.Format.Format_RGB32)
    image.fill(0)
    monkeypatch.setattr(widget, "_try_load_neighbor_preview_image", lambda _: image)

    def dimensions(*_):
        sleep(0.001)
        return 32, 32

    monkeypatch.setattr(widget, "_neighbor_source_size", dimensions)
    started = perf_counter()
    widget._apply_cached_neighbor_frames()
    assert perf_counter() - started < 0.08
    qtbot.waitUntil(lambda: len(view._editor_scene._neighbor_frame_bounds) == 999, timeout=5000)
