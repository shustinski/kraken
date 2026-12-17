from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QListWidgetItem

import contour.application.frame_lod as frame_lod_module
from contour.application.frame_lod import FixedGridFrameLayout, PyramidFrameStore, dominant_follow_candidate
from contour.graphics.editor_view import PolygonEditorView
from contour.ui.frame_matrix_view import FrameMatrixGraphicsView


class FakePyramidStore(PyramidFrameStore):
    def __init__(self) -> None:
        super().__init__([])

    def has_lod(self) -> bool:
        return True

    def available_lods(self) -> tuple[int, ...]:
        return (0, 1, 2, 3, 4)

    def frame_count(self) -> int:
        return 12

    def get_frame_size(self, frame_id: int, lod: int = 0) -> tuple[int, int]:
        scale = 2**int(lod)
        return (64 // scale, 48 // scale)

    def get_frame(self, frame_id: int, lod: int = 0) -> np.ndarray:
        width, height = self.get_frame_size(frame_id, lod)
        return np.full((height, width, 3), int(frame_id) % 255, dtype=np.uint8)

    def get_thumbnail(self, frame_id: int, lod: int = 0, max_size: int = 256) -> np.ndarray:
        return self.get_frame(frame_id, lod)


def test_fixed_grid_layout_maps_frame_ids_and_scene_positions() -> None:
    layout = FixedGridFrameLayout(frame_count=12, columns=4, frame_store=FakePyramidStore(), gap=4)

    assert layout.frame_id_to_row_col(6) == (1, 2)
    assert layout.row_col_to_frame_id(2, 3) == 11
    assert layout.frame_id_to_scene_rect(6, 1) == QRectF(72.0, 28.0, 32.0, 24.0)
    assert layout.scene_pos_to_frame_id(73.0, 29.0, 1) == 6
    assert layout.scene_pos_to_frame_id(107.0, 29.0, 1) is None


def test_editor_pyramid_mode_is_opt_in_and_selects_lod(_qt_application) -> None:
    view = PolygonEditorView()
    store = FakePyramidStore()

    view.set_pyramid_frame_store(store, frame_count=store.frame_count(), columns=4, enabled=True)

    assert view.pyramid_mode_enabled() is True
    assert view.choose_lod(1.0, 4) == 0
    assert view.choose_lod(0.20, 4) >= 1
    view.set_current_frame_id(7, center=False, emit_signal=False)
    assert view.current_frame_id() == 7


def test_frame_matrix_uses_only_three_most_zoomed_out_lods(_qt_application) -> None:
    view = FrameMatrixGraphicsView()
    store = FakePyramidStore()
    for index in range(store.frame_count()):
        item = QListWidgetItem("")
        item.setData(257, f"frame_{index}.png")
        item.setData(1258, index)
        view.addItem(item)

    view.setPyramidFrameStore(store)

    assert view.navigatorLods() == (2, 3, 4)


def test_frame_matrix_middle_mouse_drag_pans_without_selecting(_qt_application) -> None:
    view = FrameMatrixGraphicsView()
    view.setColumns(40)
    for _index in range(40 * 40):
        view.addItem(QListWidgetItem(""))
    view._publish_now()
    view.resize(200, 160)
    view.show()
    _qt_application.processEvents()
    view.horizontalScrollBar().setValue(400)
    view.verticalScrollBar().setValue(300)
    clicked: list[object] = []
    view.frameNavigationRequested.connect(clicked.append)

    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(100.0, 80.0),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(70.0, 50.0),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(70.0, 50.0),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )

    view.mousePressEvent(press)
    view.mouseMoveEvent(move)
    view.mouseReleaseEvent(release)

    assert view.horizontalScrollBar().value() == 430
    assert view.verticalScrollBar().value() == 330
    assert view._panning is False
    assert clicked == []


def test_frame_matrix_store_setup_does_not_decode_source_image(_qt_application, tmp_path, monkeypatch) -> None:
    path = tmp_path / "frame_000.png"
    path.write_bytes(b"placeholder")
    store = PyramidFrameStore.from_image_paths([path])
    view = FrameMatrixGraphicsView()

    def _fail_decode(_path):
        raise AssertionError("source image decoded on UI path")

    monkeypatch.setattr(frame_lod_module, "_load_source_image", _fail_decode)

    view.setPyramidFrameStore(store)

    assert view.navigatorLods() == (5, 6, 7)


def test_pyramid_store_forms_lods_from_image_paths(tmp_path) -> None:
    paths = []
    for index in range(2):
        path = tmp_path / f"frame_{index:03d}.png"
        cv2.imwrite(str(path), np.full((16, 20, 3), index * 40, dtype=np.uint8))
        paths.append(path)

    store = PyramidFrameStore.from_image_paths(paths)

    assert store.has_lod() is True
    assert store.frame_count() == 2
    assert store.available_lods() == (0, 1)
    assert store.get_frame_size(0, 0) == (20, 16)
    assert store.get_frame(1, 0).shape == (16, 20, 3)
    assert store.get_frame_size(1, 1) == (10, 8)
    assert store.get_frame(1, 1).shape == (8, 10, 3)


def test_pyramid_store_reuses_decoded_source_and_lod_frames(monkeypatch) -> None:
    calls: list[str] = []

    def _load(path) -> np.ndarray:
        calls.append(str(path))
        return np.zeros((32, 40, 3), dtype=np.uint8)

    monkeypatch.setattr(frame_lod_module, "_load_source_image", _load)
    store = PyramidFrameStore.from_image_paths(["frame_000.png"])

    assert store.get_frame(0, 0) is store.get_frame(0, 0)
    assert store.get_frame(0, 1) is store.get_frame(0, 1)
    assert store.get_frame_size(0, 1) == (20, 16)
    assert calls == ["frame_000.png"]


def test_frame_matrix_keeps_thumbnails_when_store_instance_is_unchanged(
    _qt_application,
) -> None:
    view = FrameMatrixGraphicsView()
    store = FakePyramidStore()
    view.setPyramidFrameStore(store)
    generation = view._pyramid_generation

    view.setPyramidFrameStore(store)

    assert view._pyramid_generation == generation


def _grid_layout() -> FixedGridFrameLayout:
    return FixedGridFrameLayout(frame_count=12, columns=4, frame_store=FakePyramidStore(), gap=4)


def test_dominant_follow_candidate_picks_rect_with_ten_percent_advantage() -> None:
    rects = {"a": QRectF(0.0, 0.0, 90.0, 100.0), "b": QRectF(100.0, 0.0, 100.0, 100.0)}
    # Вьюпорт x 0..200: a даёт 9000, b даёт 10000 — запас 11%.
    assert dominant_follow_candidate(rects, QRectF(0.0, 0.0, 200.0, 100.0), "a") == "b"


def test_dominant_follow_candidate_keeps_current_below_ten_percent() -> None:
    rects = {"a": QRectF(0.0, 0.0, 95.0, 100.0), "b": QRectF(100.0, 0.0, 100.0, 100.0)}
    assert dominant_follow_candidate(rects, QRectF(0.0, 0.0, 200.0, 100.0), "a") is None


def test_dominant_follow_candidate_beats_zero_area_current() -> None:
    rects = {"a": QRectF(0.0, 0.0, 10.0, 10.0), "b": QRectF(20.0, 0.0, 50.0, 50.0)}
    # Текущий «a» вообще вне вьюпорта — кандидат «b» выигрывает без запаса.
    assert dominant_follow_candidate(rects, QRectF(20.0, 0.0, 50.0, 50.0), "a") == "b"


def test_follow_candidate_prefers_frame_covering_viewport_better() -> None:
    # Кадр 0 (x 0..64) виден на 24 px, кадр 1 (x 68..132) — целиком (в 2,7 раза больше).
    assert _grid_layout().follow_candidate_frame_id(QRectF(40.0, 0.0, 100.0, 48.0), 0, 0) == 1


def test_follow_candidate_keeps_current_when_advantage_below_ten_percent() -> None:
    # Кадр 0 виден на 60 px (2880 px²), кадр 1 целиком (3072 px²) — запас всего ~6,7%.
    assert _grid_layout().follow_candidate_frame_id(QRectF(4.0, 0.0, 136.0, 48.0), 0, 0) is None


def test_follow_candidate_switches_when_advantage_above_ten_percent() -> None:
    # Кадр 0 виден на 50 px (2400 px²), кадр 1 целиком (3072 px²) — запас ~28%.
    assert _grid_layout().follow_candidate_frame_id(QRectF(14.0, 0.0, 126.0, 48.0), 0, 0) == 1


def test_follow_candidate_keeps_current_on_area_tie() -> None:
    # Кадры 1 и 2 видны целиком одинаково; текущий — 1.
    assert _grid_layout().follow_candidate_frame_id(QRectF(68.0, 0.0, 132.0, 48.0), 0, 1) is None


def test_follow_candidate_breaks_area_ties_toward_viewport_center() -> None:
    # Кадры 1,2,3 целиком; центр вьюпорта x=168 совпадает с центром кадра 2.
    assert _grid_layout().follow_candidate_frame_id(QRectF(68.0, 0.0, 200.0, 48.0), 0, 0) == 2


def test_follow_candidate_returns_none_when_viewport_in_gap() -> None:
    # Щель x 200..204 между кадрами 2 и 3.
    assert _grid_layout().follow_candidate_frame_id(QRectF(200.0, 0.0, 4.0, 48.0), 0, 0) is None


def _pyramid_view_following(_qt_application):
    """Вью 200x160 с пирамидой 4x3 (шаг 68x52); видна область вокруг кадра 2, текущий — 0.

    centerOn(168, 24): вьюпорт x 68..268, y -56..104 — кадры 1,2,3,5,6,7 целиком
    равной площади; центр вьюпорта совпадает с центром кадра 2.
    """
    view = PolygonEditorView()
    store = FakePyramidStore()
    view.set_pyramid_frame_store(store, frame_count=store.frame_count(), columns=4, enabled=True)
    view.resize(200, 160)
    view.show()
    _qt_application.processEvents()
    view.set_current_frame_id(0, center=False, emit_signal=False)
    emitted: list[object] = []
    view.frameNavigationRequested.connect(emitted.append)
    view.centerOn(QPointF(168.0, 24.0))
    _qt_application.processEvents()
    view._refresh_pyramid_visible_frames()
    assert view._pyramid_frame_follow_timer.isActive()
    view._pyramid_frame_follow_timer.stop()
    return view, emitted


def test_viewport_follow_switches_to_dominant_frame_after_settle(_qt_application) -> None:
    view, emitted = _pyramid_view_following(_qt_application)
    view._on_pyramid_frame_follow_timeout()
    assert emitted == [2]
    assert view.current_frame_id() == 2
    assert not view._pyramid_frame_follow_timer.isActive()


def test_viewport_follow_respects_navigation_guard_cancel(_qt_application) -> None:
    view, emitted = _pyramid_view_following(_qt_application)
    view.set_frame_navigation_guard(lambda: False)
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert view.current_frame_id() == 0
    assert not view._pyramid_frame_follow_timer.isActive()


def test_viewport_follow_defers_while_pointer_buttons_down(_qt_application) -> None:
    view, emitted = _pyramid_view_following(_qt_application)
    view._pointer_buttons_down = lambda: True
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert view.current_frame_id() == 0
    assert view._pyramid_frame_follow_timer.isActive()


def test_viewport_follow_stays_when_current_frame_dominates(_qt_application) -> None:
    # centerOn(32, 24): кадр 0 целиком, кадр 1 целиком (равная площадь) — переключения нет.
    view = PolygonEditorView()
    store = FakePyramidStore()
    view.set_pyramid_frame_store(store, frame_count=store.frame_count(), columns=4, enabled=True)
    view.resize(200, 160)
    view.show()
    _qt_application.processEvents()
    view.set_current_frame_id(0, center=False, emit_signal=False)
    view.centerOn(QPointF(32.0, 24.0))
    _qt_application.processEvents()
    view._refresh_pyramid_visible_frames()
    assert not view._pyramid_frame_follow_timer.isActive()


def test_viewport_follow_skips_while_guard_dialog_open(_qt_application) -> None:
    # Таймер сработал внутри модального цикла первого диалога: вложенный вызов
    # не должен показывать второй диалог и переключать кадр дважды.
    view, emitted = _pyramid_view_following(_qt_application)
    guard_calls: list[int] = []

    def guard() -> bool:
        guard_calls.append(1)
        if len(guard_calls) == 1:
            view._on_pyramid_frame_follow_timeout()  # имитация таймера внутри диалога
        return True

    view.set_frame_navigation_guard(guard)
    view._on_pyramid_frame_follow_timeout()
    assert len(guard_calls) == 1
    assert emitted == [2]


def test_viewport_follow_dialog_flag_cleared_after_cancel(_qt_application) -> None:
    view, emitted = _pyramid_view_following(_qt_application)
    view.set_frame_navigation_guard(lambda: False)
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert view._pyramid_frame_follow_dialog_open is False
    # Новое движение вида после отмены снова вооружает переключение.
    view.set_frame_navigation_guard(lambda: True)
    view._refresh_pyramid_visible_frames()
    view._pyramid_frame_follow_timer.stop()
    view._on_pyramid_frame_follow_timeout()
    assert emitted == [2]


def test_viewport_follow_rearms_only_on_new_movement_after_cancel(_qt_application) -> None:
    # Инвариант против «спамa» диалогов: после отмены таймер спит; новое движение
    # вида (refresh) при прежнем кандидате снова вооружает его.
    view, emitted = _pyramid_view_following(_qt_application)
    view.set_frame_navigation_guard(lambda: False)
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert not view._pyramid_frame_follow_timer.isActive()
    view._refresh_pyramid_visible_frames()
    assert view._pyramid_frame_follow_timer.isActive()


def test_viewport_follow_defers_only_while_pointer_held_in_view(_qt_application) -> None:
    # Реальное нажатие в вью откладывает автосмену; после отпускания она проходит.
    # Точка на текущем кадре — чтобы сам клик не запустил навигацию.
    view, emitted = _pyramid_view_following(_qt_application)
    press_point = view.mapFromScene(QPointF(10.0, 10.0))
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, press_point)
    assert emitted == []
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert view._pyramid_frame_follow_timer.isActive()
    view._pyramid_frame_follow_timer.stop()
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, press_point)
    view._on_pyramid_frame_follow_timeout()
    assert emitted == [2]
    assert view.current_frame_id() == 2


def test_viewport_follow_stops_rearming_when_candidate_gone_while_held(_qt_application) -> None:
    # Пока кнопка удерживается, тик без кандидата не должен оставлять вооружённый
    # таймер — иначе бесконечный холостой опрос при долгом удержании.
    view, emitted = _pyramid_view_following(_qt_application)
    view._pointer_buttons_down = lambda: True
    view._on_pyramid_frame_follow_timeout()
    assert view._pyramid_frame_follow_timer.isActive()
    view._pyramid_frame_follow_timer.stop()
    # Вид вернулся на текущий кадр: кандидата нет — тик не перезаряжается.
    view.centerOn(QPointF(32.0, 24.0))
    _qt_application.processEvents()
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert not view._pyramid_frame_follow_timer.isActive()
