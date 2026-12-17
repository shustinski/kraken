"""test_widget_interactions: test neighbor frame navigation."""
from __future__ import annotations
from unittest.mock import patch
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QGraphicsPathItem,
)
from contour.application.vector_geometry_postprocess import VectorGeometrySettings
from contour.domain import PolygonData
from contour.graphics_view import (
    EditorTool,
    PolygonEditorView,
)

from test_widget_interactions_parts.oversampled_rectangle_polygon import (
    _app,
    _rectangle_polygon,
)


class NeighborFrameNavigationMixin:
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = _app()

    def setUp(self) -> None:
        self.view = PolygonEditorView()
        self.view._editor_scene.set_vector_geometry_settings(
            VectorGeometrySettings(min_outer_area_px2=0.0, min_hole_area_to_remove_px2=0.0)
        )
        self.view.resize(320, 320)
        self.view.set_image(np.zeros((100, 100), dtype=np.uint8))
        self.view.set_polygons([_rectangle_polygon(20, 20, 80, 80)])
        self.view.set_tool(EditorTool.SELECT)
        self.view.show()
        self._app.processEvents()

    def test_neighbor_frame_vectors_are_rendered_over_neighbor_image(self) -> None:
        neighbor = QImage(25, 25, QImage.Format.Format_RGB32)
        neighbor.fill(0)
        polygon = _rectangle_polygon(10, 10, 40, 40)

        self.view.set_neighbor_frames([(1, 0, neighbor, "neighbor.jpg", [polygon], (100, 100))], 0.5)

        scene = self.view._editor_scene
        vector_items = [item for item in scene._neighbor_frame_items if isinstance(item, QGraphicsPathItem)]
        self.assertEqual(len(vector_items), 1)
        self.assertEqual(scene.neighbor_frame_path_at(QPointF(20, 20)), None)
        self.assertEqual(scene.neighbor_frame_path_at(QPointF(120, 20)), "neighbor.jpg")

    def test_select_click_computes_additive_mode_before_picking_polygon(self) -> None:
        scene = self.view._editor_scene
        with patch.object(scene, "polygon_at", return_value=1) as polygon_at:
            self._press_editor(Qt.MouseButton.LeftButton, QPointF(50.0, 50.0))

        polygon_at.assert_called_once()
        self.assertTrue(polygon_at.call_args.kwargs["cycle"])
        self.assertEqual(scene.selected_polygon_id(), 1)

    def test_conductor_recognition_mode_blocks_vector_edit_tools(self) -> None:
        self.view.set_tool(EditorTool.BRUSH)
        self.assertEqual(self.view.current_tool, EditorTool.BRUSH)

        self.view.set_conductor_recognition_mode(True)
        self.assertTrue(self.view.vector_edits_locked())
        self.assertEqual(self.view.current_tool, EditorTool.SELECT)
        self.assertNotIn(EditorTool.BRUSH, self.view.available_tools())
        self.assertNotIn(EditorTool.ADD_POLYGON, self.view.available_tools())
        self.view.set_tool(EditorTool.MOVE_VERTEX)
        self.assertEqual(self.view.current_tool, EditorTool.SELECT)

        self.view.set_conductor_recognition_mode(False)
        self.assertFalse(self.view.vector_edits_locked())
        self.assertIn(EditorTool.BRUSH, self.view.available_tools())

    def test_neighbor_frame_path_at_overlap_prefers_neighbor_without_main_vectors(self) -> None:
        neighbor = QImage(100, 100, QImage.Format.Format_RGB32)
        neighbor.fill(0)

        self.view.set_polygons([])
        self.view.set_neighbor_frames([(1, 0, neighbor, "neighbor.jpg", [], (100, 100))], 0.5, overlap_pixels=20)

        scene = self.view._editor_scene
        self.assertEqual(scene.neighbor_frame_path_at(QPointF(90, 50)), "neighbor.jpg")
        self.assertIsNone(scene.neighbor_frame_path_at(QPointF(40, 50)))

    def test_neighbor_frame_navigation_requires_double_click(self) -> None:
        neighbor = QImage(25, 25, QImage.Format.Format_RGB32)
        neighbor.fill(0)
        self.view.set_neighbor_frames(
            [(1, 0, neighbor, "neighbor.jpg", [], (100, 100))],
            0.5,
        )
        activated: list[str] = []
        preserves: list[bool] = []

        def _record(path: str, preserve_view: bool) -> None:
            activated.append(path)
            preserves.append(preserve_view)

        self.view.neighborFrameActivated.connect(_record)
        position = self.view.mapFromScene(QPointF(120.0, 20.0))

        QTest.mouseClick(
            self.view.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            position,
        )
        self._app.processEvents()
        self.assertEqual(activated, [])

        QTest.mouseDClick(
            self.view.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            position,
        )
        self._app.processEvents()
        self.assertEqual(activated, ["neighbor.jpg"])
        # Двойной клик — явное действие: кадрируем выбранный кадр (без preserve).
        self.assertEqual(preserves, [False])

    def _setup_follow_field(self, viewport_size: int = 120) -> list[str]:
        """Поле: main (0,0,100,100) и правый сосед (100,0,100,100)."""
        neighbor = QImage(100, 100, QImage.Format.Format_RGB32)
        neighbor.fill(0)
        self.view.resize(viewport_size, 120)
        self.view.set_neighbor_frames(
            [(1, 0, neighbor, "right.jpg", [], (100, 100))],
            0.5,
            overlap_pixels=0,
        )
        activated: list[str] = []
        self._follow_preserves: list[bool] = []

        def _record(path: str, preserve_view: bool) -> None:
            activated.append(path)
            self._follow_preserves.append(preserve_view)

        self.view.neighborFrameActivated.connect(_record)
        return activated

    def test_neighbor_viewport_follow_switches_to_dominant_neighbor(self) -> None:
        activated = self._setup_follow_field()
        # Вьюпорт x 90..210: main 1000 px², right 10000 px² — запас в 10 раз.
        self.view.centerOn(QPointF(150.0, 50.0))
        self._app.processEvents()
        self.assertTrue(self.view._neighbor_frame_follow_timer.isActive())
        self.view._neighbor_frame_follow_timer.stop()
        self.view._on_neighbor_frame_follow_timeout()
        self.assertEqual(activated, ["right.jpg"])
        self.assertEqual(self._follow_preserves, [True])

    def test_neighbor_viewport_follow_holds_below_ten_percent_advantage(self) -> None:
        activated = self._setup_follow_field(viewport_size=200)
        # Делим вьюпорт 48/52 между main и right.jpg (преимущество ~8% — меньше 10%).
        # Фикстура подгоняет зум под кадр, поэтому считаем в мировых координатах.
        width = self.view._pyramid_viewport_scene_rect().width()
        self.view.centerOn(QPointF(100.0 + 0.02 * width, 50.0))
        self._app.processEvents()
        visible = self.view._pyramid_viewport_scene_rect()
        main_area = (100.0 - visible.left()) * visible.height()
        right_area = (visible.right() - 100.0) * visible.height()
        self.assertLess(1.0, right_area / main_area)
        self.assertLess(right_area / main_area, 1.1)
        self.assertFalse(self.view._neighbor_frame_follow_timer.isActive())
        self.view._on_neighbor_frame_follow_timeout()
        self.assertEqual(activated, [])

    def test_neighbor_viewport_follow_respects_navigation_guard_cancel(self) -> None:
        activated = self._setup_follow_field()
        self.view.centerOn(QPointF(150.0, 50.0))
        self._app.processEvents()
        self.view.set_frame_navigation_guard(lambda: False)
        self.view._neighbor_frame_follow_timer.stop()
        self.view._on_neighbor_frame_follow_timeout()
        self.assertEqual(activated, [])
        self.assertFalse(self.view._neighbor_frame_follow_timer.isActive())

    def test_neighbor_viewport_follow_grace_suppresses_rebase_cascade(self) -> None:
        activated = self._setup_follow_field()
        self.view.centerOn(QPointF(150.0, 50.0))
        self._app.processEvents()
        self.view._neighbor_frame_follow_timer.stop()
        self.view._on_neighbor_frame_follow_timeout()
        self.assertEqual(activated, ["right.jpg"])
        # Перестройка поля после переключения не должна вызывать вторую автосмену.
        self.view.centerOn(QPointF(150.0, 60.0))
        self._app.processEvents()
        self.view._neighbor_frame_follow_timer.stop()
        self.view._on_neighbor_frame_follow_timeout()
        self.assertEqual(activated, ["right.jpg"])

    def test_neighbor_viewport_follow_defers_while_pointer_held(self) -> None:
        activated = self._setup_follow_field()
        self.view.centerOn(QPointF(150.0, 50.0))
        self._app.processEvents()
        self.view._neighbor_frame_follow_timer.stop()
        self.view._pointer_buttons_down = lambda: True
        self.view._on_neighbor_frame_follow_timeout()
        self.assertEqual(activated, [])
        self.assertTrue(self.view._neighbor_frame_follow_timer.isActive())

    def test_neighbor_viewport_follow_inactive_without_field(self) -> None:
        self.view.centerOn(QPointF(50.0, 50.0))
        self._app.processEvents()
        self.assertFalse(self.view._neighbor_frame_follow_timer.isActive())
        self.view._on_neighbor_frame_follow_timeout()  # без исключений

    def test_contact_tool_click_on_existing_via_requests_diagnostics(self) -> None:
        via = _rectangle_polygon(40, 40, 60, 60)
        via.category = "via"
        via.shape_hint = "box"
        requested: list[PolygonData] = []
        self.view.set_polygons([via])
        self.view.set_contact_recognition_mode(True)
        self.view.set_via_debug_inspection_enabled(True)
        self.view.set_tool(EditorTool.ADD_VIA)
        self.view.viaDebugRequested.connect(requested.append)

        QTest.mouseClick(
            self.view.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            self.view.mapFromScene(QPointF(50.0, 50.0)),
        )
        self._app.processEvents()

        self.assertEqual([polygon.id for polygon in requested], [1])
        self.assertEqual(len(self.view.get_polygons()), 1)

    def test_copy_and_paste_emit_profile_boundaries_and_counts(self) -> None:
        self.view._editor_scene.select_polygon(1)
        copy_started: list[None] = []
        copy_finished: list[int] = []
        paste_started: list[int] = []
        paste_finished: list[int] = []
        self.view.contactCopyStarted.connect(lambda: copy_started.append(None))
        self.view.contactCopyFinished.connect(copy_finished.append)
        self.view.contactPasteStarted.connect(paste_started.append)
        self.view.contactPasteFinished.connect(paste_finished.append)

        self.view.copy_selected()
        self.view.start_paste_mode()
        QTest.mouseClick(
            self.view.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            self.view.mapFromScene(QPointF(15.0, 15.0)),
        )
        self._app.processEvents()

        self.assertEqual(len(copy_started), 1)
        self.assertEqual(copy_finished, [1])
        self.assertEqual(paste_started, [1])
        self.assertEqual(paste_finished, [1])
        self.assertEqual(len(self.view.get_polygons()), 1)

    def test_paste_preview_reuses_items_while_pointer_moves(self) -> None:
        self.view._editor_scene.select_polygon(1)
        self.view.copy_selected()
        self.view.start_paste_mode()
        initial_items = list(self.view._paste_preview_items)

        self.view._update_paste_preview(QPointF(30.0, 30.0))
        self.view._update_paste_preview(QPointF(60.0, 70.0))

        self.assertEqual(len(initial_items), 1)
        self.assertEqual(self.view._paste_preview_items, initial_items)
        self.assertEqual(
            initial_items[0].pos(),
            QPointF(
                60.0 - self.view._clipboard_anchor.x(),
                70.0 - self.view._clipboard_anchor.y(),
            ),
        )
