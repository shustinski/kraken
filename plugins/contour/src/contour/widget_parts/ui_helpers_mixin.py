from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ..widget import PolygonExtractionWidget

from PyQt6.QtCore import QRectF, QTimer
from PyQt6.QtWidgets import QMessageBox

from contour.graphics.tool_mode_logic import is_via_polygon

from ..adapters.qt.object_validity import qt_object_is_valid, safe_viewport
from ..ui.icon_set import icon_colors
from ..ui.styles import toolbar_button_stylesheet
from ._imports import (
    EDITOR_ACTION_TOOLTIPS,
    EDITOR_TOOL_TOOLTIPS,
    GENERAL_CONTROL_TOOLTIPS,
    TOOLBAR_BUTTON_SIZE_PX,
    TOOLBAR_ICON_CANVAS_SIZE_PX,
    TOOLBAR_ICON_SIZE_PX,
    VIA_SEARCH_MODE_HYBRID,
    VIA_SEARCH_MODE_TEMPLATE,
    BrushMode,
    DeleteVertexMode,
    EditorTool,
    PolygonCreateMode,
    PreviewProcessingRequest,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColor,
    QComboBox,
    QEvent,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPointF,
    QPolygonF,
    QPushButton,
    QSignalBlocker,
    QSize,
    Qt,
    QToolButton,
    QVBoxLayout,
    QWidget,
    _localized_text,
    active_language,
    append_shortcut_to_tooltip,
    build_editor_toolbar,
    build_visual_panel,
    create_editor_action_icon,
    create_editor_tool_icon,
    normalize_via_search_mode,
    retranslate_ui,
    tool_shortcut_native_text,
    tr,
)
from .host_contract import WidgetMixinHost


class WidgetUiHelpersMixin(WidgetMixinHost):
    def _review_mixed_frame(self) -> None:
        """Review mixed geometry without blocking navigation or discarding edits."""
        if not self._editor_polygons_are_current_frame():
            return
        scene = self.polygon_editor._editor_scene
        vias = frozenset(key for key, polygon in scene._polygons.items() if is_via_polygon(polygon))
        contours = frozenset(scene._polygons.keys() - vias)
        path = self._workspace.current_image_path
        signature = (path, vias, contours)
        previous = getattr(self, "_mixed_frame_prompt", None)
        if signature == getattr(self, "_mixed_frame_review_signature", None):
            return
        self._mixed_frame_review_signature = signature
        if previous is not None:
            previous.close()
        self._mixed_frame_prompt = None
        scene.set_review_highlight(set())
        self._update_editor_selection_status()
        if not vias or not contours:
            return
        minority = vias if len(vias) < len(contours) else contours if len(contours) < len(vias) else set()
        scene.set_review_highlight(minority)
        def focus_minority() -> None:
            if (
                not minority or self._mixed_frame_prompt is not prompt
                or self._workspace.current_image_path != path
                or self._mixed_frame_review_signature != signature
            ):
                return
            bounds = QRectF()
            for polygon_id in minority:
                item = scene._polygon_items.get(polygon_id)
                if item is not None:
                    bounds = bounds.united(item.sceneBoundingRect())
            if not bounds.isEmpty():
                self.polygon_editor.fitInView(bounds.adjusted(-40, -40, 40, 40), Qt.AspectRatioMode.KeepAspectRatio)

        # The frame swap also schedules centering on the main raster. Focus
        # after that callback so it cannot immediately undo the review focus.
        QTimer.singleShot(0, focus_minority)
        ru = self._ui_language == "ru"
        prompt = QMessageBox(self)
        prompt.setWindowTitle("Смешанные объекты" if ru else "Mixed objects")
        prompt.setText(
            f"В кадре полигонов: {len(contours)}; контактов: {len(vias)}. Какой тип удалить?"
            if ru
            else f"Frame polygons: {len(contours)}; contacts: {len(vias)}. Which type should be removed?"
        )
        prompt.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel
        )
        prompt.button(QMessageBox.StandardButton.Yes).setText("Удалить контакты" if ru else "Delete contacts")
        prompt.button(QMessageBox.StandardButton.No).setText("Удалить полигоны" if ru else "Delete polygons")
        prompt.button(QMessageBox.StandardButton.Cancel).setText("Отмена" if ru else "Cancel")
        choice = QMessageBox.StandardButton.Cancel
        if minority:
            choice = QMessageBox.StandardButton.Yes if minority == vias else QMessageBox.StandardButton.No
        prompt.setDefaultButton(choice)
        prompt.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        prompt.setModal(False)

        def finished(result: int) -> None:
            if self._mixed_frame_prompt is not prompt:
                return
            self._mixed_frame_prompt = None
            if self._workspace.current_image_path != path or not self._editor_polygons_are_current_frame():
                return
            scene.set_review_highlight(set())
            if result not in (QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No):
                return
            remove_vias = result == QMessageBox.StandardButton.Yes
            remove_ids = [polygon.id for polygon in scene._polygons.values() if is_via_polygon(polygon) == remove_vias]
            scene._push_polygon_layer_replacement(
                remove_polygon_ids=remove_ids,
                add_polygons=[],
                description="Удалить контакты" if remove_vias else "Удалить полигоны",
                run_postprocess=False,
            )

        prompt.finished.connect(finished)
        self._mixed_frame_prompt = prompt
        prompt.show()

    def _build_visual_panel(self) -> QWidget:
        return build_visual_panel(self)

    def _build_editor_toolbar(self) -> QWidget:
        return build_editor_toolbar(self)

    def _sync_editor_via_size(self) -> None:
        self.polygon_editor.set_via_size(float(self.via_width_spin.value()), float(self.via_height_spin.value()))
        self._sync_editor_contact_minimum_distance()

    def _sync_editor_contact_minimum_distance(self) -> None:
        mode = normalize_via_search_mode(self.via_search_mode_combo.currentData())
        bright_distance = float(self.bright_via_nms_distance_spin.value())
        template_distance = float(self.via_template_nms_distance_spin.value())
        if mode == VIA_SEARCH_MODE_TEMPLATE:
            distance = template_distance
        elif mode == VIA_SEARCH_MODE_HYBRID:
            distance = max(bright_distance, template_distance)
        else:
            distance = bright_distance
        self.polygon_editor.set_minimum_contact_distance(distance)

    def _configure_toolbar_button(
        self,
        button: QToolButton,
        icon: QIcon,
        text: str,
        *,
        checkable: bool = False,
    ) -> None:
        button_size = self._toolbar_button_size_px()
        icon_size = self._toolbar_icon_size_px()
        button.setIcon(icon)
        # Line icons are drawn on a 24 px grid with their own margin; show
        # them at that size, centred in the square button.
        button.setIconSize(QSize(icon_size, icon_size))
        # The shared Kraken theme fills and pads every QToolButton. A
        # widget-level stylesheet replaces those ancestor rules, so the flat
        # look and the active-tool backdrop must live here or they never show.
        # refresh_editor_icons() rebuilds both after a theme change.
        button.setStyleSheet(toolbar_button_stylesheet(icon_colors(), checkable=checkable))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setToolTip(text)
        button.setStatusTip(text)
        button.setAccessibleName(text)
        button.setAutoRaise(False)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setFixedSize(button_size, button_size)
        button.setCheckable(checkable)

    def _on_editor_tool_button_clicked(self, tool: EditorTool) -> None:
        shift_clicked = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.polygon_editor.set_tool(tool)
        self.polygon_editor.setFocus(Qt.FocusReason.ShortcutFocusReason)
        if shift_clicked:
            self._cycle_editor_tool_mode(tool)

    def _on_available_editor_tools_changed(self, available_tools: Iterable[EditorTool] | None) -> None:
        available = set(available_tools) if available_tools is not None else set()
        if hasattr(self, "_tool_buttons"):
            for tool, button in self._tool_buttons.items():
                button.setVisible(tool in available)
        edits_locked = bool(
            hasattr(self, "polygon_editor") and self.polygon_editor.vector_edits_locked()
        )
        if hasattr(self, "undo_button"):
            self.undo_button.setEnabled(not edits_locked)
        if hasattr(self, "redo_button"):
            self.redo_button.setEnabled(not edits_locked)
        if hasattr(self, "antialias_opened_cif_button"):
            self.antialias_opened_cif_button.setEnabled(
                not edits_locked and not bool(getattr(self, "_antialias_running", False))
            )
        if hasattr(self, "_tool_parameter_blocks"):
            self._place_active_tool_parameters_near_tool_button(self.polygon_editor.current_tool)

    def _cycle_editor_tool_mode(self, tool: EditorTool) -> None:
        combo = None
        if tool == EditorTool.ADD_POLYGON and hasattr(self, "polygon_mode_combo"):
            combo = self.polygon_mode_combo
        elif tool == EditorTool.BRUSH and hasattr(self, "brush_mode_combo"):
            combo = self.brush_mode_combo
        elif tool == EditorTool.TRACE_PEN and hasattr(self, "trace_mode_combo"):
            combo = self.trace_mode_combo
        elif tool == EditorTool.DELETE_VERTEX and hasattr(self, "delete_vertex_mode_combo"):
            combo = self.delete_vertex_mode_combo
        if combo is None or combo.count() < 2:
            return
        combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())

    def _sync_polygon_mode_combo(self, mode: PolygonCreateMode) -> None:
        self._sync_mode_combo(self.polygon_mode_combo, mode)

    def _sync_brush_mode_combo(self, mode: BrushMode) -> None:
        self._sync_mode_combo(self.brush_mode_combo, mode)

    def _sync_trace_mode_combo(self, mode: BrushMode) -> None:
        self._sync_mode_combo(self.trace_mode_combo, mode)

    def _sync_delete_vertex_mode_combo(self, mode: DeleteVertexMode) -> None:
        self._sync_mode_combo(self.delete_vertex_mode_combo, mode)

    def _sync_mode_combo(self, combo: QComboBox, mode: object) -> None:
        index = combo.findData(mode)
        if index < 0 or index == combo.currentIndex():
            return
        blocker = QSignalBlocker(combo)
        try:
            combo.setCurrentIndex(index)
        finally:
            del blocker

    def _create_editor_tool_icon(self, tool: EditorTool) -> QIcon:
        return create_editor_tool_icon(tool)

    def _create_editor_action_icon(self, action: str) -> QIcon:
        return create_editor_action_icon(action)

    @staticmethod
    def _toolbar_icon_size_px() -> int:
        return TOOLBAR_ICON_SIZE_PX

    @staticmethod
    def _toolbar_button_size_px() -> int:
        return TOOLBAR_BUTTON_SIZE_PX

    @staticmethod
    def _toolbar_icon_canvas_size_px() -> int:
        return TOOLBAR_ICON_CANVAS_SIZE_PX

    def _tr(self, key: str, default: str = "", **kwargs) -> str:
        return tr(key, default=default, language=self._ui_language, **kwargs)

    def _set_common_tooltip(self, widget: QWidget | None, key: str) -> None:
        if widget is None:
            return
        tooltip = _localized_text(GENERAL_CONTROL_TOOLTIPS, key, self._ui_language)
        widget.setToolTip(tooltip)
        widget.setStatusTip(tooltip)

    def _mode_text(self, key: str) -> str:
        if self._ui_language == "ru":
            mapping = {
                "polygon_points": "По точкам",
                "polygon_rectangle": "Прямоугольник",
                "brush_freeform": "Произвольная",
                "brush_45deg": "45° шаг",
                "delete_single": "Вершина",
                "delete_area": "Область",
            }
        else:
            mapping = {
                "polygon_points": "By points",
                "polygon_rectangle": "Rectangle",
                "brush_freeform": "Freeform",
                "brush_45deg": "45° constrained",
                "delete_single": "Single vertex",
                "delete_area": "Area",
            }
        return mapping[key]

    def _busy_indicator_text(self) -> str:
        if self._busy_progress_stage:
            return self._busy_progress_stage
        return "Обработка..." if self._ui_language == "ru" else "Processing..."

    def _preview_progress_stages(self) -> list[tuple[int, str]]:
        ru = self._ui_language == "ru"
        if getattr(self, "_preview_running_signature", None) is not None:
            request = getattr(self, "_preview_running_request_for_progress", None)
            settings = getattr(request, "contour_settings", None)
            if getattr(settings, "object_type", "") == "via" or getattr(settings, "output_mode", "") == "box":
                return [
                    (12, "Подготовка изображения" if ru else "Preparing image"),
                    (32, "Поиск ярких/тёмных пиков контактов" if ru else "Finding contact peaks"),
                    (58, "Проверка размера, формы и контраста" if ru else "Checking size, shape and contrast"),
                    (78, "Подавление дублей" if ru else "Merging duplicate candidates"),
                    (92, "Построение контуров контактов" if ru else "Building contact contours"),
                ]
        return [
            (18, "Подготовка изображения" if ru else "Preparing image"),
            (48, "Построение маски" if ru else "Building mask"),
            (76, "Извлечение контуров" if ru else "Extracting contours"),
            (92, "Обновление редактора" if ru else "Updating editor"),
        ]

    def _reset_busy_progress(self, request: PreviewProcessingRequest | None = None) -> None:
        self._preview_running_request_for_progress = request
        self._busy_progress_value = 0
        self._busy_progress_stage = self._preview_progress_stages()[0][1]
        if hasattr(self, "preview_busy_progress"):
            self.preview_busy_progress.setRange(0, 100)
            self.preview_busy_progress.setValue(0)
            self.preview_busy_progress.setFormat("%p%")
        if hasattr(self, "preview_busy_label"):
            self.preview_busy_label.setText(self._busy_indicator_text())
            self.preview_busy_label.setToolTip(f"{self._busy_indicator_text()} - 0%")

    def _advance_busy_progress(self) -> None:
        if self._preview_running_request_id is None:
            return
        stages = self._preview_progress_stages()
        cap = stages[-1][0]
        if self._busy_progress_value < cap:
            step = 3 if self._busy_progress_value < 60 else 1
            self._busy_progress_value = min(cap, self._busy_progress_value + step)
        for threshold, label in stages:
            if self._busy_progress_value <= threshold:
                self._busy_progress_stage = label
                break
        if hasattr(self, "preview_busy_progress"):
            self.preview_busy_progress.setValue(self._busy_progress_value)
        if hasattr(self, "preview_busy_label"):
            self.preview_busy_label.setText(self._busy_indicator_text())
            self.preview_busy_label.setToolTip(f"{self._busy_indicator_text()} - {self._busy_progress_value}%")

    def _set_progress_status(self, key: str, **kwargs) -> None:
        self._progress_status_key = key
        self._progress_status_kwargs = dict(kwargs)

    def set_ui_language(self, language: str | None) -> None:
        self._ui_language = active_language(language)
        self._batch_processor.set_ui_language(self._ui_language)
        if hasattr(self, "polygon_editor"):
            self.polygon_editor.set_ui_language(self._ui_language)
        self._retranslate_ui()
        self._update_editor_selection_status()
        if hasattr(self, "recognition_mode_combo"):
            self._update_extraction_profile_controls_state()
        if hasattr(self, "gamification_panel"):
            self.gamification_panel.set_ui_language(self._ui_language)

    def _retranslate_ui(self) -> None:
        # This mixin runs only as part of the assembled widget built by the UI builders.
        retranslate_ui(cast("PolygonExtractionWidget", self))
        if hasattr(self, "via_color_label_widget") and self.via_color_label_widget is not None:
            self.via_color_label_widget.setText("Цвет контактов" if self._ui_language == "ru" else "Contact color")

    def _update_tool_button_texts(self) -> None:
        texts = {
            EditorTool.RULER: self._tr("tool_ruler", "Ruler"),
            EditorTool.ADD_VIA: self._tr("tool_add_via", "Contact"),
            EditorTool.SELECT: self._tr("tool_select", "Выбор" if self._ui_language == "ru" else "Select"),
            EditorTool.PAN: self._tr("tool_pan", "Панорамирование" if self._ui_language == "ru" else "Pan"),
            EditorTool.ADD_POLYGON: self._tr(
                "tool_add_polygon", "Полигон" if self._ui_language == "ru" else "Add polygon"
            ),
            EditorTool.BRUSH: self._tr("tool_brush", "Кисть" if self._ui_language == "ru" else "Brush"),
            EditorTool.TRACE_PEN: self._tr("tool_trace_pen", "Trace pen"),
            EditorTool.ADD_VERTEX: self._tr(
                "tool_add_vertex", "Добавить вершину" if self._ui_language == "ru" else "Add vertex"
            ),
            EditorTool.DELETE_VERTEX: self._tr(
                "tool_delete_vertex", "Удалить вершину" if self._ui_language == "ru" else "Delete vertex"
            ),
            EditorTool.MOVE_VERTEX: self._tr(
                "tool_move_vertex", "Переместить вершину" if self._ui_language == "ru" else "Move vertex"
            ),
            EditorTool.ANTIALIAS: self._tr(
                "tool_antialias", "Антиалиасинг" if self._ui_language == "ru" else "Antialias"
            ),
        }
        for tool, button in self._tool_buttons.items():
            label = texts.get(tool, tool.value)
            if tool == EditorTool.RULER:
                label = self._tr("tool_ruler", "Линейка" if self._ui_language == "ru" else "Ruler")
            tooltip_pair = EDITOR_TOOL_TOOLTIPS.get(tool)
            base_tip = (tooltip_pair[0] if self._ui_language == "ru" else tooltip_pair[1]) if tooltip_pair else label
            shortcut_tip = tool_shortcut_native_text(tool)
            tooltip = append_shortcut_to_tooltip(base_tip, shortcut_tip)
            button.setToolTip(tooltip)
            button.setStatusTip(tooltip)
            button.setAccessibleName(label)

    def _update_action_button_texts(self) -> None:
        undo_key = QKeySequence(QKeySequence.StandardKey.Undo).toString(QKeySequence.SequenceFormat.NativeText)
        redo_key = QKeySequence(QKeySequence.StandardKey.Redo).toString(QKeySequence.SequenceFormat.NativeText)
        for button, label in [
            (self.undo_button, self._tr("undo_button", "Отменить" if self._ui_language == "ru" else "Undo")),
            (self.redo_button, self._tr("redo_button", "Повторить" if self._ui_language == "ru" else "Redo")),
            (self.zoom_in_button, self._tr("zoom_in_button", "Увеличить" if self._ui_language == "ru" else "Zoom in")),
            (
                self.zoom_out_button,
                self._tr("zoom_out_button", "Уменьшить" if self._ui_language == "ru" else "Zoom out"),
            ),
            (self.fit_button, self._tr("fit_button", "Подогнать" if self._ui_language == "ru" else "Fit")),
        ]:
            button.setAccessibleName(label)
        shortcuts_map = {
            self.undo_button: undo_key,
            self.redo_button: redo_key,
            self.zoom_in_button: "",
            self.zoom_out_button: "",
            self.fit_button: "",
        }
        for button, tooltip_key in (
            (self.undo_button, "undo_button"),
            (self.redo_button, "redo_button"),
            (self.zoom_in_button, "zoom_in_button"),
            (self.zoom_out_button, "zoom_out_button"),
            (self.fit_button, "fit_button"),
        ):
            tooltip = _localized_text(EDITOR_ACTION_TOOLTIPS, tooltip_key, self._ui_language)
            shortcut = shortcuts_map.get(button, "")
            full_tip = append_shortcut_to_tooltip(tooltip, shortcut) if shortcut else tooltip
            button.setToolTip(full_tip)
            button.setStatusTip(full_tip)

    def _on_editor_tool_changed(self, tool) -> None:
        if hasattr(self, "_tool_buttons"):
            button = self._tool_buttons.get(tool)
            if button is not None and not button.isChecked():
                button.setChecked(True)
        is_ruler = tool == EditorTool.RULER
        self.ruler_status_label.setVisible(is_ruler)
        if is_ruler and not self.ruler_status_label.text():
            self.ruler_status_label.setText(
                self._tr(
                    "ruler_idle_label",
                    "Потяните на изображении для измерения"
                    if self._ui_language == "ru"
                    else "Drag on the image to measure",
                )
            )
        elif not is_ruler:
            self.ruler_status_label.clear()
        if hasattr(self, "_polygon_toolbar_block"):
            self._polygon_toolbar_block.setVisible(tool == EditorTool.ADD_POLYGON)
        if hasattr(self, "_brush_toolbar_block"):
            self._brush_toolbar_block.setVisible(tool == EditorTool.BRUSH)
        if hasattr(self, "_trace_toolbar_block"):
            self._trace_toolbar_block.setVisible(tool == EditorTool.TRACE_PEN)
        if hasattr(self, "_via_toolbar_block"):
            self._via_toolbar_block.setVisible(tool == EditorTool.ADD_VIA)
        if hasattr(self, "_delete_vertex_toolbar_block"):
            self._delete_vertex_toolbar_block.setVisible(tool == EditorTool.DELETE_VERTEX)
        self._place_active_tool_parameters_near_tool_button(tool)
        self._on_effective_polygon_create_mode_changed(self.polygon_editor.effective_polygon_create_mode())

    def _place_active_tool_parameters_near_tool_button(self, tool: EditorTool) -> None:
        if not hasattr(self, "_tool_parameter_blocks"):
            return
        blocks = self._tool_parameter_blocks
        for block in blocks.values():
            if block is not None:
                block.setVisible(False)
        active_block = blocks.get(tool)
        if active_block is None:
            return
        active_block.setVisible(True)

    def _on_effective_polygon_create_mode_changed(self, mode: PolygonCreateMode) -> None:
        if not hasattr(self, "polygon_draw_mode_indicator"):
            return
        # Keep mode switching/hotkeys functional, but do not render mode text in work area/toolbar.
        _ = mode
        self.polygon_draw_mode_indicator.clear()

    def _update_ruler_status(self, text: str) -> None:
        if not text:
            if self.polygon_editor.current_tool == EditorTool.RULER:
                self.ruler_status_label.setText(
                    self._tr(
                        "ruler_idle_label",
                        "Потяните на изображении для измерения"
                        if self._ui_language == "ru"
                        else "Drag on the image to measure",
                    )
                )
            else:
                self.ruler_status_label.clear()
            return
        self.ruler_status_label.setText(text)

    def _update_editor_selection_status(self, *_args: object) -> None:
        if not hasattr(self, "polygon_editor"):
            return
        contact_count, polygon_count = self.polygon_editor.selected_object_counts()
        if self._ui_language == "ru":
            if contact_count and polygon_count:
                text = f"Выделено контактов: {contact_count}; полигонов: {polygon_count}"
            elif contact_count:
                text = f"Выделено контактов: {contact_count}"
            elif polygon_count:
                text = f"Выделено полигонов: {polygon_count}"
            else:
                text = ""
        elif contact_count and polygon_count:
            text = f"Selected contacts: {contact_count}; polygons: {polygon_count}"
        elif contact_count:
            text = f"Selected contacts: {contact_count}"
        elif polygon_count:
            text = f"Selected polygons: {polygon_count}"
        else:
            text = ""
        review = getattr(self, "_mixed_frame_review_signature", None)
        if review and review[0] == self._workspace.current_image_path and review[1] and review[2]:
            vias, contours = len(review[1]), len(review[2])
            totals = (
                f"Полигонов: {contours}; контактов: {vias}"
                if self._ui_language == "ru"
                else f"Polygons: {contours}; contacts: {vias}"
            )
            text = f"{totals}. {text}" if text else totals
        self.selectionStatusChanged.emit(text)

    def _retranslate_editor_mode_combos(self) -> None:
        polygon_mode = self.polygon_mode_combo.currentData()
        brush_mode = self.brush_mode_combo.currentData()
        trace_mode = self.trace_mode_combo.currentData()
        delete_mode = self.delete_vertex_mode_combo.currentData()

        self.polygon_mode_combo.setItemText(0, self._mode_text("polygon_points"))
        self.polygon_mode_combo.setItemText(1, self._mode_text("polygon_rectangle"))
        if self.brush_mode_combo.count() > 0:
            self.brush_mode_combo.setItemText(0, self._mode_text("brush_freeform"))
        if self.brush_mode_combo.count() > 1:
            self.brush_mode_combo.setItemText(1, self._mode_text("brush_45deg"))
        if self.trace_mode_combo.count() > 0:
            self.trace_mode_combo.setItemText(0, self._mode_text("brush_freeform"))
        if self.trace_mode_combo.count() > 1:
            self.trace_mode_combo.setItemText(1, self._mode_text("brush_45deg"))
        self.delete_vertex_mode_combo.setItemText(0, self._mode_text("delete_single"))
        self.delete_vertex_mode_combo.setItemText(1, self._mode_text("delete_area"))

        polygon_index = self.polygon_mode_combo.findData(polygon_mode)
        brush_index = self.brush_mode_combo.findData(brush_mode)
        trace_index = self.trace_mode_combo.findData(trace_mode)
        delete_index = self.delete_vertex_mode_combo.findData(delete_mode)
        if polygon_index >= 0:
            self.polygon_mode_combo.setCurrentIndex(polygon_index)
        if brush_index >= 0:
            self.brush_mode_combo.setCurrentIndex(brush_index)
        elif self.brush_mode_combo.count() > 0:
            self.brush_mode_combo.setCurrentIndex(0)
        if trace_index >= 0:
            self.trace_mode_combo.setCurrentIndex(trace_index)
        if delete_index >= 0:
            self.delete_vertex_mode_combo.setCurrentIndex(delete_index)

        self._on_effective_polygon_create_mode_changed(self.polygon_editor.effective_polygon_create_mode())

    def _retranslate_contour_mode_combos(self) -> None:
        current_retrieval = self.retrieval_mode_combo.currentData()
        for index in range(self.retrieval_mode_combo.count()):
            mode_name = str(self.retrieval_mode_combo.itemData(index))
            self.retrieval_mode_combo.setItemText(index, self._tr(f"retrieval_mode.{mode_name}", default=mode_name))
        if current_retrieval is not None:
            self.retrieval_mode_combo.setCurrentIndex(self.retrieval_mode_combo.findData(current_retrieval))

        current_approximation = self.approximation_mode_combo.currentData()
        for index in range(self.approximation_mode_combo.count()):
            mode_name = str(self.approximation_mode_combo.itemData(index))
            self.approximation_mode_combo.setItemText(
                index,
                self._tr(f"approximation_mode.{mode_name}", default=mode_name),
            )
        if current_approximation is not None:
            self.approximation_mode_combo.setCurrentIndex(self.approximation_mode_combo.findData(current_approximation))

    def _wrap_group(self, title: str, widget: QWidget) -> QWidget:
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        layout.addWidget(widget)
        return group

    def _build_checkbox_spin_row(self, checkbox: QCheckBox, spinbox: QAbstractSpinBox) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(checkbox, 1)
        layout.addWidget(spinbox)
        return widget

    def _build_checkbox_range_row(
        self,
        checkbox: QCheckBox,
        min_spinbox: QAbstractSpinBox,
        max_spinbox: QAbstractSpinBox,
    ) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(checkbox, 1)
        layout.addWidget(min_spinbox)
        layout.addWidget(max_spinbox)
        return widget

    def _build_range_row(self, min_spinbox: QAbstractSpinBox, max_spinbox: QAbstractSpinBox) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(min_spinbox)
        layout.addWidget(max_spinbox)
        return widget

    def _configure_icon_only_button(self, button: QPushButton, icon: QIcon) -> None:
        button.setText("")
        button.setIcon(icon)
        button.setIconSize(QSize(20, 20))
        button.setFixedWidth(36)
        button.setMinimumHeight(30)

    def _refresh_files_icon(self) -> QIcon:
        pixmap = QPixmap(24, 24)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#22C55E"), 2.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(5, 5, 14, 14, 35 * 16, 285 * 16)
        arrow = QPolygonF([QPointF(18.0, 5.0), QPointF(18.2, 11.0), QPointF(13.2, 8.0)])
        painter.setBrush(QColor("#22C55E"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(arrow)
        painter.end()
        return QIcon(pixmap)

    def _configure_compact_form(self, form: QFormLayout) -> None:
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setVerticalSpacing(2)
        form.setHorizontalSpacing(6)

    def _disable_spinbox_wheel_changes(self) -> None:
        self._disable_wheel_value_changes()

    def _disable_wheel_value_changes(self) -> None:
        app = QApplication.instance()
        if app is not None and not getattr(self, "_wheel_value_app_filter_installed", False):
            app.installEventFilter(self)
            self._wheel_value_app_filter_installed = True
        for widget in (*self.findChildren(QAbstractSpinBox), *self.findChildren(QComboBox)):
            self._register_no_wheel_value_widget(widget)

    def _remove_wheel_value_app_filter(self) -> None:
        if not getattr(self, "_wheel_value_app_filter_installed", False):
            return
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._wheel_value_app_filter_installed = False

    def _register_spinbox(self, spinbox: QAbstractSpinBox) -> None:
        self._register_no_wheel_value_widget(spinbox)

    def _register_no_wheel_value_widget(self, widget) -> None:
        if widget is None or not qt_object_is_valid(widget):
            return
        widget.installEventFilter(self)
        for child in widget.findChildren(QWidget):
            child.installEventFilter(self)
        line_edit = getattr(widget, "lineEdit", None)
        if callable(line_edit):
            editor = line_edit()
            if editor is not None:
                editor.installEventFilter(self)

    def _owns_descendant_widget(self, watched) -> bool:
        if watched is None or not qt_object_is_valid(watched):
            return False
        try:
            return watched is self or self.isAncestorOf(watched)
        except RuntimeError:
            return False

    def _enclosing_value_control(self, watched):
        node = watched
        while node is not None:
            if isinstance(node, (QComboBox, QAbstractSpinBox)):
                return node
            if node is self:
                break
            node = node.parentWidget() if hasattr(node, "parentWidget") else None
        return None

    def _combo_popup_is_open(self, control) -> bool:
        if not isinstance(control, QComboBox):
            return False
        view = control.view()
        return view is not None and view.isVisible()

    def eventFilter(self, watched, event) -> bool:
        event_type = event.type()
        if event_type == QEvent.Type.Wheel:
            control = self._enclosing_value_control(watched)
            if (
                control is not None
                and self._owns_descendant_widget(control)
                and not self._combo_popup_is_open(control)
            ):
                # Do not re-dispatch the same QWheelEvent: a scroll viewport would
                # deliver it back to the widget under the cursor and change the value.
                return True
        elif (
            event_type == QEvent.Type.KeyPress
            and hasattr(self, "_handle_frame_matrix_arrow_key_event")
            and not getattr(self, "_closing", False)
        ):
            arrow_key_targets: set[object] = set()
            for attr_name in ("polygon_editor", "thumbnail_grid"):
                widget = getattr(self, attr_name, None)
                if qt_object_is_valid(widget):
                    arrow_key_targets.add(widget)
                    viewport = safe_viewport(widget)
                    if viewport is not None:
                        arrow_key_targets.add(viewport)
            if watched in arrow_key_targets and self._handle_frame_matrix_arrow_key_event(event):
                return True
        return super().eventFilter(watched, event)

    def _build_color_button(self, color: str, handler) -> QPushButton:
        button = QPushButton(color)
        button.clicked.connect(handler)
        self._update_color_button(button, color)
        return button

    def _update_color_button(self, button: QPushButton, color_value: str) -> None:
        button.setText(color_value)
        button.setStyleSheet(f"background-color: {color_value}; color: #111111;")
