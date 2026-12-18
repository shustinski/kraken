"""test_widget_interactions: test frame matrix navigation."""
from __future__ import annotations
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSignalBlocker
from PyQt6.QtGui import QImage, QPolygonF
from PyQt6.QtTest import QTest

from contour.application.processing import ImageProcessingState
from contour.application.services.workspace_session import WorkspaceLoadResult


class FrameMatrixNavigationMixin:
    def test_frame_matrix_navigation_loads_main_editor_frame(self) -> None:
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        loaded: list[tuple[str, bool]] = []
        self.widget.load_image = lambda path, **kwargs: loaded.append(  # type: ignore[method-assign]
            (str(Path(path)), bool(kwargs.get("preserve_editor_view_position")))
        )

        self.widget._on_frame_navigation_requested(2)

        self.assertEqual(loaded, [(paths[2], True)])
        self.assertEqual(str(Path(self.widget._workspace.current_image_path or "")), paths[2])

    def test_frame_matrix_navigation_uses_image_list_signal_and_starts_loading(self) -> None:
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        self.widget._set_image_list_paths(paths)
        loaded: list[tuple[str, bool]] = []
        self.widget.load_image = lambda path, **kwargs: loaded.append(  # type: ignore[method-assign]
            (str(Path(path)), bool(kwargs.get("preserve_editor_view_position")))
        )

        self.widget.thumbnail_grid.frameNavigationRequested.emit(2)
        QTest.qWait(300)

        self.assertEqual(
            str(Path(self.widget._image_list_path_from_proxy_index(self.widget.image_list.currentIndex()) or "")),
            paths[2],
        )
        self.assertEqual(loaded, [(paths[2], False)])

    def test_frame_matrix_navigation_does_not_center_editor_scene(self) -> None:
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        self.widget.load_image = lambda _path, **_kwargs: None  # type: ignore[method-assign]

        with patch.object(self.widget.polygon_editor, "set_current_frame_id") as set_frame_mock:
            self.widget._on_frame_navigation_requested(2)

        set_frame_mock.assert_called_once_with(2, center=False, emit_signal=False)

    def test_neighbor_activation_threads_preserve_view_to_load(self) -> None:
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        loaded: list[tuple[str, bool]] = []
        self.widget.load_image = lambda path, **kwargs: loaded.append(  # type: ignore[method-assign]
            (str(Path(path)), bool(kwargs.get("preserve_editor_view_position")))
        )

        # Двойной клик — центрируем; автосмена следованием — без перемещения сцены.
        self.widget._on_neighbor_frame_activated(paths[1], False)
        self.widget._on_neighbor_frame_activated(paths[2], True)

        self.assertEqual(loaded, [(paths[1], False), (paths[2], True)])

    def test_follow_activation_arms_atomic_commit(self) -> None:
        # Автосмена следованием (preserve_view=True) вооружает единственный атомарный коммит:
        # до load_image выставляем _follow_commit_in_flight, чтобы следующий за загрузкой
        # (единственный) _finish_frame_load_ui его застал и применил бесшовный визуал.
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        self.widget.load_image = lambda *_a, **_k: None  # type: ignore[method-assign]
        self.widget._image_path_in_image_list = lambda _p: False  # type: ignore[method-assign]

        self.widget._on_neighbor_frame_activated(paths[1], True)

        self.assertEqual(self.widget._follow_commit_in_flight, str(Path(paths[1])))
        # re-anchor флаг в активации НЕ выставляем — им владеет транзакция коммита (R1).
        self.assertIsNot(getattr(self.widget, "_follow_reanchor_in_place", False), True)

    def test_follow_commit_supersede_latest_wins_via_reactivation(self) -> None:
        # «Последний отдых побеждает» на уровне проводки: новая follow-активация перезаписывает
        # _follow_commit_in_flight путём последнего кадра. (Защиту от позднего finish устаревшей
        # загрузки обеспечивает отдельный supersede-guard в _begin_frame_load — здесь не проверяется.)
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        self.widget.load_image = lambda *_a, **_k: None  # type: ignore[method-assign]
        self.widget._image_path_in_image_list = lambda _p: False  # type: ignore[method-assign]

        self.widget._on_neighbor_frame_activated(paths[1], True)
        self.widget._on_neighbor_frame_activated(paths[2], True)

        self.assertEqual(self.widget._follow_commit_in_flight, str(Path(paths[2])))

    def test_follow_commit_flag_cleared_by_non_follow_load(self) -> None:
        # Залипание: follow-загрузка прервалась (ошибка/supersede) → флаг остался = путь кандидата.
        # Поздняя ручная навигация (без follow_commit) НЕ должна подхватить stale follow-коммит.
        # Проверяем через РЕАЛЬНОЕ тело load_image (мокнут только begin_frame_load), чтобы
        # присваивание флага в начале тела действительно выполнилось.
        stale = str(Path(r"d:\frames\stale.png"))
        other = str(Path(r"d:\frames\manual.png"))
        self.widget._follow_commit_in_flight = stale
        self.widget._follow_view_anchor = (stale, QPointF(1, 2))
        with patch.object(self.widget, "_begin_frame_load"):
            self.widget.load_image(other)
        self.assertIsNone(self.widget._follow_commit_in_flight)
        self.assertIsNone(self.widget._follow_view_anchor)

    def test_follow_commit_flag_set_by_follow_load(self) -> None:
        # Follow-загрузка (follow_commit=True) через РЕАЛЬНОЕ тело load_image выставляет флаг
        # и сохраняет якорь (не гасит его).
        path = str(Path(r"d:\frames\follow.png"))
        anchor = (path, QPointF(3, 4))
        self.widget._follow_view_anchor = anchor
        with patch.object(self.widget, "_begin_frame_load"):
            self.widget.load_image(path, preserve_editor_view_position=True, follow_commit=True)
        self.assertEqual(self.widget._follow_commit_in_flight, str(Path(path)))
        self.assertEqual(self.widget._follow_view_anchor, anchor)


    def test_follow_activation_without_preserve_view_arms_nothing(self) -> None:
        # Ручной выбор/двойной клик (preserve_view=False) НЕ вооружает атомарный коммит:
        # штатный путь загрузки остаётся нетронутым.
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        self.widget.load_image = lambda *_a, **_k: None  # type: ignore[method-assign]
        self.widget._image_path_in_image_list = lambda _p: False  # type: ignore[method-assign]

        self.widget._on_neighbor_frame_activated(paths[1], False)

        self.assertIsNone(self.widget._follow_commit_in_flight)

    def test_follow_activation_arms_world_anchor_from_viewport_center(self) -> None:
        # Мир под центром вьюпорта должен сохраниться после ре-анкера поля: цель centerOn
        # = центр вьюпорта минус левый верхний угол кандидата (он переедет в (0,0)).
        editor = self.widget.polygon_editor
        scene = editor._editor_scene
        target_path = r"d:\frames\right.png"
        scene._neighbor_frame_bounds = [(target_path, QRectF(100, 0, 50, 50))]
        with patch.object(editor, "mapToScene", return_value=QPolygonF([
            QPointF(0, 0), QPointF(100, 0), QPointF(100, 80), QPointF(0, 80),
        ])):
            self.widget._arm_follow_view_anchor(target_path)
        self.assertIsNotNone(self.widget._follow_view_anchor)
        self.assertEqual(self.widget._follow_view_anchor[0], str(Path(target_path)))
        self.assertEqual(self.widget._follow_view_anchor[1], QPointF(50 - 100, 40 - 0))

    def test_follow_view_anchor_recenters_view_on_apply(self) -> None:
        target = QPointF(-50.0, 40.0)
        path = r"d:\frames\right.png"
        self.widget._follow_view_anchor = (str(Path(path)), target)
        editor = self.widget.polygon_editor
        with patch.object(editor, "centerOn") as center_on:
            self.widget._apply_follow_view_anchor(path)
        center_on.assert_called_once_with(target)
        # Якорь одноразовый: повторное применение не двигает вид.
        with patch.object(editor, "centerOn") as center_on_again:
            self.widget._apply_follow_view_anchor(path)
        center_on_again.assert_not_called()

    def test_follow_view_anchor_ignored_for_other_frame(self) -> None:
        self.widget._follow_view_anchor = (str(Path(r"d:\frames\right.png")), QPointF(1, 2))
        editor = self.widget.polygon_editor
        with patch.object(editor, "centerOn") as center_on:
            self.widget._apply_follow_view_anchor(r"d:\frames\other.png")
        center_on.assert_not_called()
        # Чужой кадр не должен съедать якорь своего кадра.
        self.assertIsNotNone(self.widget._follow_view_anchor)

    def _seed_follow_field(self, paths: list[str], current: str) -> None:
        """Реально разложить поле соседей относительно ``current`` (sync, не in-place).

        После этого ``_neighbor_sync_image_path == current`` и specs посчитаны от него.
        Нужен как исходное состояние перед follow-коммитом, чтобы засвидетельствовать, что
        коммит ПЕРЕПРИВЯЗЫВАЕТ поле на новое место, а не оставляет его от старого кадра.
        """
        widget = self.widget
        widget._workspace._image_paths = list(paths)
        widget._image_path_to_index = {path: index for index, path in enumerate(paths)}
        widget._image_paths_ordered = None
        widget._neighbor_queued_paths = set()
        widget._neighbor_sync_image_path = None
        widget._workspace._current_image_path = current
        widget._workspace._current_state = ImageProcessingState(
            image_path=current, source_image=np.zeros((32, 32), dtype=np.uint8)
        )
        image = QImage(32, 32, QImage.Format.Format_RGB32)
        image.fill(0)
        with patch.object(widget, "_ensure_neighbor_pyramid_or_prompt", return_value=True), \
             patch.object(widget, "_try_load_neighbor_preview_image", return_value=image):
            widget._sync_neighbor_frames()

    def test_follow_commit_visual_reanchors_field_in_place_sync(self) -> None:
        # А1 (главный инвариант MF-1): sync-подмена main -> НАСТОЯЩИЙ in-place ре-анкер поля.
        # Проверяем РЕАЛЬНЫЙ _sync_neighbor_frames/_apply_cached_neighbor_frames (не мокаем их):
        # после коммита поле перепривязано относительно нового current (кандидат B больше НЕ
        # сосед, предыдущий current A ПРИСУТСТВУЕТ как сосед), sync-путь продвинут, поле НЕ
        # чистилось (in-place), якорь применён ровно один.
        widget = self.widget
        editor = widget.polygon_editor
        scene = editor._editor_scene
        with QSignalBlocker(widget.show_neighbor_frames_checkbox):
            widget.show_neighbor_frames_checkbox.setChecked(True)
        with QSignalBlocker(widget.show_neighbor_vectors_checkbox):
            widget.show_neighbor_vectors_checkbox.setChecked(False)
        a = str(Path(r"d:\frames\a.png"))
        b = str(Path(r"d:\frames\b.png"))
        # Исходное состояние: поле разложено относительно A (B — сосед справа, смещение +1).
        self._seed_follow_field([a, b], a)
        self.assertEqual(str(Path(widget._neighbor_sync_image_path)), a)
        seed_paths = {p for _c, _r, p in widget._neighbor_frame_specs}
        self.assertEqual(seed_paths, {b})
        # Смоделировать follow-коммит A→B: workspace уже на B (как после активации следования).
        widget._workspace._current_image_path = b
        widget._workspace._current_state = ImageProcessingState(
            image_path=b, source_image=np.zeros((32, 32), dtype=np.uint8)
        )
        widget._pending_editor_frame_apply = None
        target = QPointF(-50.0, 40.0)
        widget._follow_commit_in_flight = b
        widget._follow_view_anchor = (b, target)
        # Спай очистки поля + leaf-рендера; счётчик очистки сбрасываем ПОСЛЕ засева.
        clear_calls: list[bool] = []
        real_clear = scene.clear_neighbor_frames

        def _spy_clear():
            clear_calls.append(True)
            real_clear()

        scene.clear_neighbor_frames = _spy_clear  # type: ignore[method-assign]
        image = QImage(32, 32, QImage.Format.Format_RGB32)
        image.fill(0)
        applied_frames: list = []
        try:
            with patch.object(widget, "_apply_frame_to_editor") as apply_frame, \
                 patch.object(widget, "_ensure_neighbor_pyramid_or_prompt", return_value=True), \
                 patch.object(widget, "_try_load_neighbor_preview_image", return_value=image), \
                 patch.object(editor, "set_neighbor_frames",
                              side_effect=lambda frames, *_a, **_k: applied_frames.append(frames)), \
                 patch.object(editor, "centerOn") as center_on:
                clear_calls.clear()  # засева не считаем — измеряем только время коммита
                applied = widget._apply_follow_commit_visual(b)
        finally:
            scene.clear_neighbor_frames = real_clear  # type: ignore[method-assign]

        self.assertIs(applied, True)
        # sync-ветка: _apply_frame_to_editor не оставил pending → финализация прямо сейчас.
        apply_frame.assert_called_once()
        self.assertIsNone(getattr(widget, "_pending_editor_frame_apply", None))
        # РЕАЛЬНЫЙ re-anchor: sync-путь продвинут на нового current, поле не чистилось.
        self.assertEqual(str(Path(widget._neighbor_sync_image_path)), b)
        self.assertEqual(clear_calls, [])
        # Specs пересчитаны относительно B: кандидат B — не сосед, предыдущий current A — сосед.
        spec_paths = {p for _c, _r, p in widget._neighbor_frame_specs}
        self.assertNotIn(b, spec_paths)
        self.assertIn(a, spec_paths)
        # Leaf-рендер получил соседа A на смещении -1 (вправо от текущего кадра был B — теперь A слева).
        self.assertTrue(applied_frames)
        rendered = {(col, path) for col, _row, _img, path, _poly, _size in applied_frames[-1]}
        self.assertIn((-1, a), rendered)
        self.assertFalse(any(p == b for _c, p in rendered))
        # Якорь применён ровно один раз и к цели; коммит-флаг погашен, in-place-флаг сброшен.
        center_on.assert_called_once_with(target)
        self.assertIsNone(widget._follow_commit_in_flight)
        self.assertIs(getattr(widget, "_follow_pending_finalize", None), None)
        self.assertIs(widget._follow_reanchor_in_place, False)

    def test_follow_commit_visual_orders_main_then_field_then_viewport(self):
        # Инвариант load-bearing: главный кадр кандидата подменяется ВНУТРИ одной no-paint
        # транзакции и ДО ре-анкера поля и якоря вьюпорта; ре-анкер идёт НАСТОЯЩИМ
        # ``_sync_neighbor_frames`` при взведённом in-place флаге; флаг сброшен. Иначе в (0,0)
        # останется старый кадр. ``_sync_neighbor_frames`` здесь заглушён только чтобы зафиксировать
        # ПОРЯДОК оркестрации; корректность re-anchor проверяет отдельный test_..._in_place_sync.
        widget = self.widget
        target = QPointF(-50.0, 40.0)
        path = r"d:\frames\right.png"
        widget._follow_commit_in_flight = str(Path(path))
        widget._follow_view_anchor = (str(Path(path)), target)
        widget._pending_editor_frame_apply = None
        editor = widget.polygon_editor
        events: list[str] = []

        def _record_suspend(cb):
            events.append("suspend:enter")
            try:
                cb()
            finally:
                events.append("suspend:exit")

        def _record_apply(*args, **kwargs):
            events.append("main")
            apply_calls.append(kwargs)

        def _record_field():
            events.append("field")
            # re-anchor-флаг обязан быть взведён именно на время перестройки поля.
            flag_during_field.append(bool(widget._follow_reanchor_in_place))

        def _record_center(_point):
            events.append("view")

        apply_calls: list[dict] = []
        flag_during_field: list[bool] = []
        with patch.object(widget, "_apply_frame_to_editor", side_effect=_record_apply), \
             patch.object(widget, "_sync_neighbor_frames", side_effect=_record_field), \
             patch.object(editor, "centerOn", side_effect=_record_center), \
             patch.object(widget, "_center_editor_on_current_main_image") as recenter, \
             patch.object(widget, "_suspend_editor_viewport_updates", side_effect=_record_suspend):
            applied = widget._apply_follow_commit_visual(path)

        assert applied is True
        # Ровно одна транзакция; main→field→view лежат СТРОГО внутри её границ.
        self.assertEqual(events, ["suspend:enter", "main", "field", "view", "suspend:exit"])
        # Порядок main → поле → вьюпорт подтверждён позициями.
        self.assertLess(events.index("main"), events.index("field"))
        self.assertLess(events.index("field"), events.index("view"))
        # Укладка главного кадра: без очистки поля и без отдельного запроса синка соседей.
        self.assertEqual(len(apply_calls), 1)
        kwargs = apply_calls[0]
        self.assertIs(kwargs["clear_neighbors"], False)
        self.assertIs(kwargs["sync_neighbors"], False)
        self.assertIs(kwargs["defer_neighbors"], True)
        self.assertIs(kwargs["defer_heavy_overlays"], True)
        self.assertIs(kwargs["preserve_view"], True)
        # Поле перестроено при взведённом in-place флаге, а после транзакции флаг сброшен.
        self.assertEqual(flag_during_field, [True])
        self.assertIs(widget._follow_reanchor_in_place, False)
        # Якорь применён к цели; штатное центрирование не дёргается.
        recenter.assert_not_called()
        self.assertIsNone(widget._follow_commit_in_flight)

    def test_follow_commit_visual_defers_finalize_when_main_async(self) -> None:
        # А2 (первая половина, MF-2): async-подмена main (пиксмы кандидата нет) НЕ должна
        # преждевременно двигать вьюпорт или трогать якорь/поле — финализация откладывается.
        widget = self.widget
        editor = widget.polygon_editor
        b = str(Path(r"d:\frames\b.png"))
        target = QPointF(-50.0, 40.0)
        widget._follow_commit_in_flight = b
        widget._follow_view_anchor = (b, target)

        def _async_apply(*_a, **_k):
            # main отложен: реальный _apply_frame_to_editor оставил бы ровно такой pending.
            widget._pending_editor_frame_apply = (b, [], True)

        with patch.object(widget, "_apply_frame_to_editor", side_effect=_async_apply), \
             patch.object(widget, "_sync_neighbor_frames") as sync_field, \
             patch.object(editor, "centerOn") as center_on:
            applied = widget._apply_follow_commit_visual(b)

        self.assertIs(applied, True)
        self.assertEqual(widget._follow_pending_finalize, b)
        # Ни якорь, ни поле не тронуты преждевременно: якорь ещё выставлен, centerOn не дёрган.
        center_on.assert_not_called()
        sync_field.assert_not_called()
        self.assertIsNotNone(widget._follow_view_anchor)
        self.assertEqual(widget._follow_view_anchor, (b, target))

    def _run_async_follow_flush(self) -> dict[str, object]:
        """А2 (вторая половина): real ``_flush_pending_editor_frame_apply`` finalizes follow.

        Поле засеяно относительно A, коммит отложил финализацию на B (async). Возвращает запись
        вызовов, чтобы проверить in-place ре-анкер (без очист) и единственный якорь.
        """
        widget = self.widget
        editor = widget.polygon_editor
        scene = editor._editor_scene
        with QSignalBlocker(widget.show_neighbor_frames_checkbox):
            widget.show_neighbor_frames_checkbox.setChecked(True)
        with QSignalBlocker(widget.show_neighbor_vectors_checkbox):
            widget.show_neighbor_vectors_checkbox.setChecked(False)
        a = str(Path(r"d:\frames\a.png"))
        b = str(Path(r"d:\frames\b.png"))
        self._seed_follow_field([a, b], a)
        # Коммит уже отложил финализацию: workspace на B, pending-подмена main и finalize на B.
        widget._workspace._current_image_path = b
        widget._workspace._current_state = ImageProcessingState(
            image_path=b, source_image=np.zeros((32, 32), dtype=np.uint8)
        )
        widget._pending_editor_frame_apply = (b, [], True)
        widget._follow_pending_finalize = b
        target = QPointF(-50.0, 40.0)
        widget._follow_view_anchor = (b, target)

        clear_calls: list[bool] = []
        real_clear = scene.clear_neighbor_frames

        def _spy_clear():
            clear_calls.append(True)
            real_clear()

        scene.clear_neighbor_frames = _spy_clear  # type: ignore[method-assign]
        image = QImage(32, 32, QImage.Format.Format_RGB32)
        image.fill(0)
        record: dict[str, object] = {"center_on": [], "clear": None}
        try:
            with patch.object(widget, "_apply_editor_vectors_for_frame") as _vec, \
                 patch.object(widget, "_schedule_deferred_frame_overlays"), \
                 patch.object(widget, "_update_vector_edit_status_label"), \
                 patch.object(widget, "_schedule_deferred_geometry_validation"), \
                 patch.object(widget, "_ensure_neighbor_pyramid_or_prompt", return_value=True), \
                 patch.object(widget, "_try_load_neighbor_preview_image", return_value=image), \
                 patch.object(widget, "_schedule_neighbor_frames_after_main_image_ready") as sched, \
                 patch.object(editor, "centerOn",
                              side_effect=lambda point, *_a: record["center_on"].append(point)):
                clear_calls.clear()  # измеряем только время финализации
                widget._flush_pending_editor_frame_apply(b)
        finally:
            scene.clear_neighbor_frames = real_clear  # type: ignore[method-assign]
        record["clear"] = clear_calls
        record["sched"] = sched
        record["spec_paths"] = {p for _c, _r, p in widget._neighbor_frame_specs}
        record["sync_path"] = widget._neighbor_sync_image_path
        record["pending"] = getattr(widget, "_pending_editor_frame_apply", None)
        return record

    def test_follow_commit_visual_finalizes_field_and_anchor_on_main_flush(self) -> None:
        # А2 (вторая половина): на приземлении main финализация выполняет РЕАЛЬНЫЙ in-place
        # ре-анкер (без очист) и применяет якорь ровно один; штатный пересинк соседей пропущен.
        record = self._run_async_follow_flush()
        # Pending main потреблён, finalize снят.
        self.assertIsNone(record["pending"])
        self.assertIsNone(self.widget._follow_pending_finalize)
        # Поле реально перепривязано на B и НЕ чистилось (in-place).
        self.assertEqual(str(Path(record["sync_path"])), str(Path(self.widget._workspace.current_image_path or "")))
        self.assertEqual(record["clear"], [])
        spec_paths = record["spec_paths"]
        self.assertNotIn(str(Path(r"d:\frames\b.png")), spec_paths)
        self.assertIn(str(Path(r"d:\frames\a.png")), spec_paths)
        # Якорь применён ровно один (main теперь в (0,0)); штатный пересинк соседей не дёрган.
        self.assertEqual(record["center_on"], [QPointF(-50.0, 40.0)])
        record["sched"].assert_not_called()

    def test_flush_pending_editor_frame_still_resyncs_without_follow(self) -> None:
        # Регресс: при отсутствии отложенной follow-финализации flush по-прежнему зовёт
        # штатный пересинк соседей (защита от регресса в non-follow пути).
        widget = self.widget
        path = str(Path(r"d:\frames\plain.png"))
        widget._follow_pending_finalize = None
        widget._workspace._current_image_path = path
        widget._workspace._current_state = ImageProcessingState(
            image_path=path, source_image=np.zeros((32, 32), dtype=np.uint8)
        )
        widget._pending_editor_frame_apply = (path, [], True)
        with patch.object(widget, "_apply_editor_vectors_for_frame"), \
             patch.object(widget, "_schedule_deferred_frame_overlays"), \
             patch.object(widget, "_update_vector_edit_status_label"), \
             patch.object(widget, "_schedule_deferred_geometry_validation"), \
             patch.object(widget, "_schedule_neighbor_frames_after_main_image_ready") as sched:
            widget._flush_pending_editor_frame_apply(path)
        sched.assert_called_once()

    def test_finish_frame_load_ui_defers_anchor_while_finalize_pending(self) -> None:
        # А3: хвост finish не дёргает якорь, когда финализация follow отложена на приземление
        # main (иначе преждевременный скачок к ещё не подменённому кадру); без finalize — как раньше.
        widget = self.widget
        path = str(Path(r"d:\frames\right.png"))
        state = ImageProcessingState(image_path=path, source_image=np.zeros((8, 8), dtype=np.uint8))
        widget._workspace._current_image_path = path
        widget._workspace._current_state = state
        anchor_calls: list[object] = []

        def _noop(*_a, **_k):
            return None

        def _run(finalize_pending: bool) -> list[object]:
            widget._follow_pending_finalize = path if finalize_pending else None
            anchor_calls.clear()
            with patch.object(widget, "_apply_follow_commit_visual", return_value=True), \
                 patch.object(widget, "_show_produced_recognition_for_current_file", side_effect=_noop), \
                 patch.object(widget, "_save_persisted_current_image_path", side_effect=_noop), \
                 patch.object(widget, "_is_extraction_mode_enabled", return_value=False), \
                 patch.object(widget, "_handle_gamification_ui_event", side_effect=_noop), \
                 patch.object(widget, "_find_matching_cif_path", return_value=None), \
                 patch.object(widget, "_clear_stale_preprocessed_image_for_current_pipeline", side_effect=_noop), \
                 patch.object(widget, "_defer_frame_chrome_updates", side_effect=_noop), \
                 patch.object(widget, "_apply_follow_view_anchor",
                              side_effect=lambda p, *_a, **_k: anchor_calls.append(p)), \
                 patch.object(widget, "_resume_frame_matrix_thumbnail_loading", side_effect=_noop), \
                 patch.object(widget, "_prepared_image_update_required", return_value=False), \
                 patch.object(widget, "_append_log", side_effect=_noop), \
                 patch.object(widget, "_schedule_frame_prefetch", side_effect=_noop):
                widget._finish_frame_load_ui(
                    WorkspaceLoadResult(image_path=path, state=state, cache_hit=True),
                    load_vectors=False,
                )
            return list(anchor_calls)

        # Финализация отложена → якорь НЕ применяется на хвосте finish.
        self.assertEqual(_run(True), [])
        # Нет отложенной финализации → якорь применяется как раньше.
        self.assertEqual(_run(False), [path])

    def _run_finish_frame_load_with_follow(self, handled: bool) -> dict[str, int]:
        """Прогоняет _finish_frame_load_ui с подставленным результатом follow-коммита.

        Возвращает счётчики штатного визуального пути поля, чтобы проверить: при
        handled=True очист/центрирование/синк соседей для этого кадра не выполняются,
        но обязательная не-визуальная логика (сохранение пути, prefetch) остаётся.
        """
        widget = self.widget
        path = str(Path(r"d:\frames\right.png"))
        state = ImageProcessingState(image_path=path, source_image=np.zeros((8, 8), dtype=np.uint8))
        counts = {"apply": 0, "center": 0, "sync": 0, "prefetch": 0, "save": 0}
        widget._workspace._current_image_path = path
        widget._workspace._current_state = state

        def _noop(*_args, **_kwargs):
            return None

        with patch.object(widget, "_apply_follow_commit_visual", return_value=handled) as follow, \
             patch.object(widget, "_show_produced_recognition_for_current_file", side_effect=_noop), \
             patch.object(widget, "_save_persisted_current_image_path",
                          side_effect=lambda *_a, **_k: counts.__setitem__("save", counts["save"] + 1)), \
             patch.object(widget, "_is_extraction_mode_enabled", return_value=False), \
             patch.object(widget, "_handle_gamification_ui_event", side_effect=_noop), \
             patch.object(widget, "_find_matching_cif_path", return_value=None), \
             patch.object(widget, "_clear_stale_preprocessed_image_for_current_pipeline", side_effect=_noop), \
             patch.object(widget, "_apply_frame_to_editor",
                          side_effect=lambda *_a, **_k: counts.__setitem__("apply", counts["apply"] + 1)), \
             patch.object(widget, "_center_editor_on_current_main_image",
                          side_effect=lambda *_a, **_k: counts.__setitem__("center", counts["center"] + 1)), \
             patch.object(widget, "_request_neighbor_frame_sync",
                          side_effect=lambda *_a, **_k: counts.__setitem__("sync", counts["sync"] + 1)), \
             patch.object(widget, "_defer_frame_chrome_updates", side_effect=_noop), \
             patch.object(widget, "_apply_follow_view_anchor", side_effect=_noop), \
             patch.object(widget, "_resume_frame_matrix_thumbnail_loading", side_effect=_noop), \
             patch.object(widget, "_prepared_image_update_required", return_value=False), \
             patch.object(widget, "_append_log", side_effect=_noop), \
             patch.object(widget, "_schedule_frame_prefetch",
                          side_effect=lambda *_a, **_k: counts.__setitem__("prefetch", counts["prefetch"] + 1)):
            widget._finish_frame_load_ui(
                WorkspaceLoadResult(image_path=path, state=state, cache_hit=True),
                load_vectors=False,
            )
        follow.assert_called_once_with(path)
        return counts

    def test_finish_frame_load_ui_skips_field_path_on_follow_commit(self):
        counts = self._run_finish_frame_load_with_follow(handled=True)
        # Визуал применён атомарно: штатного очист/центрирование/синка для этого кадра нет.
        self.assertEqual(counts["apply"], 0)
        self.assertEqual(counts["center"], 0)
        self.assertEqual(counts["sync"], 0)
        # Обязательная не-визуальная логика сохранена.
        self.assertEqual(counts["save"], 1)
        self.assertEqual(counts["prefetch"], 1)

    def test_finish_frame_load_ui_uses_field_path_without_follow_commit(self):
        counts = self._run_finish_frame_load_with_follow(handled=False)
        # Без follow-коммита штатный путь поля выполняется как раньше (без регрессий).
        self.assertEqual(counts["apply"], 1)
        self.assertEqual(counts["center"], 1)
        self.assertEqual(counts["sync"], 1)
        self.assertEqual(counts["save"], 1)
        self.assertEqual(counts["prefetch"], 1)

    def _run_finish_frame_load_with_real_visual(self, follow_armed: bool) -> dict[str, object]:
        """Прогоняет РЕАЛЬНЫЙ ``_finish_frame_load_ui`` с РЕАЛЬНЫМ ``_apply_follow_commit_visual``.

        В отличие от ``_run_finish_frame_load_with_follow`` (который мокает сам коммит и
        проверяет только диспетчер finish), здесь атомарный коммит не подменён: проверка
        проходит НАСКОВОЗЬ — дошёл ли finish до реального атома и что именно тот сделал.
        При ``follow_armed=True`` выставляется ``_follow_commit_in_flight`` + якорь; иначе флаг
        чист (штатный путь). Возвращает запись вызовов, чтобы отличить атом от штатной укладки.
        """
        widget = self.widget
        path = str(Path(r"d:\frames\right.png"))
        target = QPointF(-50.0, 40.0)
        state = ImageProcessingState(image_path=path, source_image=np.zeros((8, 8), dtype=np.uint8))
        widget._workspace._current_image_path = path
        widget._workspace._current_state = state
        if follow_armed:
            widget._follow_commit_in_flight = path
            widget._follow_view_anchor = (path, target)
        else:
            widget._follow_commit_in_flight = None
            widget._follow_view_anchor = None
        record: dict[str, object] = {
            "apply_calls": [], "field": 0, "center": 0, "sync": 0,
            "center_on": [], "prefetch": 0, "save": 0,
        }

        def _noop(*_args, **_kwargs):
            return None

        with patch.object(widget, "_show_produced_recognition_for_current_file", side_effect=_noop), \
             patch.object(widget, "_save_persisted_current_image_path",
                          side_effect=lambda *_a, **_k: record.__setitem__("save", int(record["save"]) + 1)), \
             patch.object(widget, "_is_extraction_mode_enabled", return_value=False), \
             patch.object(widget, "_handle_gamification_ui_event", side_effect=_noop), \
             patch.object(widget, "_find_matching_cif_path", return_value=None), \
             patch.object(widget, "_clear_stale_preprocessed_image_for_current_pipeline", side_effect=_noop), \
             patch.object(widget, "_apply_frame_to_editor",
                          side_effect=lambda *_a, **kw: record["apply_calls"].append(kw)), \
             patch.object(widget, "_sync_neighbor_frames",
                          side_effect=lambda *_a, **_k: record.__setitem__("field", int(record["field"]) + 1)), \
             patch.object(widget, "_center_editor_on_current_main_image",
                          side_effect=lambda *_a, **_k: record.__setitem__("center", int(record["center"]) + 1)), \
             patch.object(widget, "_request_neighbor_frame_sync",
                          side_effect=lambda *_a, **_k: record.__setitem__("sync", int(record["sync"]) + 1)), \
             patch.object(widget, "_defer_frame_chrome_updates", side_effect=_noop), \
             patch.object(widget, "_suspend_editor_viewport_updates", side_effect=lambda cb: cb()), \
             patch.object(widget.polygon_editor, "centerOn",
                          side_effect=lambda point, *_a: record["center_on"].append(point)), \
             patch.object(widget, "_resume_frame_matrix_thumbnail_loading", side_effect=_noop), \
             patch.object(widget, "_prepared_image_update_required", return_value=False), \
             patch.object(widget, "_append_log", side_effect=_noop), \
             patch.object(widget, "_schedule_frame_prefetch",
                          side_effect=lambda *_a, **_k: record.__setitem__("prefetch", int(record["prefetch"]) + 1)):
            widget._finish_frame_load_ui(
                WorkspaceLoadResult(image_path=path, state=state, cache_hit=True),
                load_vectors=False,
            )
        return record

    def test_finish_frame_load_runs_follow_commit_when_armed(self) -> None:
        # ГЛАВНЫЙ сквозной инвариант: вооружённый follow-коммит -> finish выполняет ИМЕННО
        # атомарную укладку (главный кадр без очист/синка + поле на месте + возврат якоря),
        # а штатные центрирование и синк соседей НЕ дёргаются. Защита от возврата к затенению/
        # штатной очистке поля — корневой причине мерцания при автосмене кадра.
        record = self._run_finish_frame_load_with_real_visual(follow_armed=True)
        apply_calls = record["apply_calls"]
        # Ровно одна укладка главного кадра — атомарная: без очистки поля и без отдельного синка.
        self.assertEqual(len(apply_calls), 1)
        kwargs = apply_calls[0]
        self.assertIs(kwargs["clear_neighbors"], False)
        self.assertIs(kwargs["sync_neighbors"], False)
        self.assertIs(kwargs["preserve_view"], True)
        # Поле перестроено на месте один раз.
        self.assertEqual(record["field"], 1)
        # Вьюпорт возвращён в запомненную мировую точку (якорь применён именно атомом).
        self.assertEqual(record["center_on"], [QPointF(-50.0, 40.0)])
        # Штатный путь поля подавлен полностью.
        self.assertEqual(record["center"], 0)
        self.assertEqual(record["sync"], 0)
        # Флаг коммита погашен (коммит одноразовый).
        self.assertIsNone(self.widget._follow_commit_in_flight)
        # Обязательная не-визуальная логика сохранена.
        self.assertEqual(record["save"], 1)
        self.assertEqual(record["prefetch"], 1)

    def test_finish_frame_load_uses_normal_path_when_not_armed(self) -> None:
        # Без вооружения finish идёт штатно: укладка с очисткой поля + центрирование + синк
        # соседей, без возврата якоря. Это «противоположная половина» главного инварианта.
        record = self._run_finish_frame_load_with_real_visual(follow_armed=False)
        apply_calls = record["apply_calls"]
        self.assertEqual(len(apply_calls), 1)
        self.assertIs(apply_calls[0]["clear_neighbors"], True)
        self.assertEqual(record["center"], 1)
        self.assertEqual(record["sync"], 1)
        # Атомарный возврат якоря не выполнялся.
        self.assertEqual(record["center_on"], [])

    def test_matrix_navigation_leaves_normal_finish_not_follow_commit(self) -> None:
        # Матричная навигация (preserve_view=True, но follow_commit=False) НЕ вооружает
        # атомарный коммит: единственный обработчик follow не взводится, а finish укладывает
        # кадр штатно (центрирование + очистка/перестройка поля), а не атомом. Дополняет
        # покрытие Task 4 (там только двойной клик/не-arm и общий сброс флага) именно матрицей.
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        loaded: list[dict[str, object]] = []
        self.widget.load_image = lambda path, **kwargs: loaded.append(  # type: ignore[method-assign]
            {
                "path": str(Path(path)),
                "preserve": bool(kwargs.get("preserve_editor_view_position", False)),
                "follow_commit": bool(kwargs.get("follow_commit", False)),
            }
        )

        self.widget._on_frame_navigation_requested(2)

        # Матрица сохраняет вьюпорт, но НИКОГДА не просит атомарный follow-коммит.
        self.assertEqual(loaded, [{"path": paths[2], "preserve": True, "follow_commit": False}])
        # Follow-обработчик не взведён → finish кладёт кадр штатно, а не атомом.
        self.assertIsNone(self.widget._follow_commit_in_flight)
        record = self._run_finish_frame_load_with_real_visual(follow_armed=False)
        self.assertEqual(record["center"], 1)
        self.assertEqual(record["sync"], 1)
        self.assertEqual(record["center_on"], [])

    def test_neighbor_follow_inactive_in_pyramid_mode(self) -> None:
        # В режиме пирамиды автосмена следованием выключена: _neighbor_follow_active()
        # возвращает False даже при непустом поле соседей (guard проверяется, а не пустота).
        editor = self.widget.polygon_editor
        scene = editor._editor_scene
        scene._neighbor_frame_bounds = [(r"d:\frames\near.png", QRectF(100, 0, 50, 50))]
        try:
            # Контрольная: без пирамиды follow активен (значит ниже False даёт именно guard).
            with patch.object(editor, "pyramid_mode_enabled", return_value=False):
                self.assertTrue(editor._neighbor_follow_active())
            with patch.object(editor, "pyramid_mode_enabled", return_value=True):
                self.assertFalse(editor._neighbor_follow_active())
        finally:
            scene._neighbor_frame_bounds = []

    def test_frame_matrix_navigation_cancel_keeps_current_frame(self) -> None:
        paths = [str(Path(rf"d:\frames\frame_{index:03d}.png")) for index in range(3)]
        self.widget._workspace._image_paths = paths
        self.widget._workspace._current_image_path = paths[0]
        self.widget._set_image_list_paths(paths)
        selection = self.widget.image_list.selectionModel()
        if selection is not None:
            with QSignalBlocker(selection):
                self.widget.image_list.setCurrentIndex(self.widget._image_list_proxy.index(0, 0))
        self.widget.show_frame_matrix_checkbox.setChecked(True)
        self.widget.show_frame_matrix_thumbnails_checkbox.setChecked(False)
        self.widget._thumbnail_build_chunk_size = 100
        self.widget._rebuild_thumbnail_grid()
        self._wait_for_thumbnail_grid_count(3)
        loaded: list[str] = []
        self.widget.load_image = lambda path, **_kwargs: loaded.append(str(Path(path)))  # type: ignore[method-assign]
        self.widget._try_leave_current_frame = lambda: False  # type: ignore[method-assign]

        self.widget._on_frame_navigation_requested(2)

        self.assertEqual(loaded, [])
        self.assertEqual(str(Path(self.widget._workspace.current_image_path or "")), paths[0])
        self.assertEqual(
            str(Path(self.widget._image_list_path_from_proxy_index(self.widget.image_list.currentIndex()) or "")),
            paths[0],
        )
