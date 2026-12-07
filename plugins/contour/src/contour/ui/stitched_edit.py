"""Contour drawing tools on a single registered region spanning tile boundaries."""

from __future__ import annotations

from pathlib import Path

import cv2
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout

from contour.application.stitched_edit import StitchedRegion
from contour.graphics.editor_scene import PolygonEditorScene
from contour.graphics.editor_view import PolygonEditorView
from contour.graphics.tool_mode_logic import is_via_polygon
from contour.graphics.tools import EditorTool, PolygonCreateMode


class _RegisteredScene(PolygonEditorScene):
    """Keep box contacts independent of conductor booleans in a combined registered view."""

    def available_editor_tools(self):
        return super().available_editor_tools() | {
            EditorTool.ADD_VIA,
            EditorTool.ADD_POLYGON,
            EditorTool.BRUSH,
            EditorTool.TRACE_PEN,
            EditorTool.MOVE_VERTEX,
            EditorTool.DELETE_POLYGON,
        }

    def can_add_via(self):
        return True

    def can_add_polygon(self):
        return True

    def _find_overlapping_polygon_ids(self, **kwargs):
        ids = super()._find_overlapping_polygon_ids(**kwargs)
        return [key for key in ids if not is_via_polygon(self._polygons[key])]


class StitchedEditDialog(QDialog):
    @classmethod
    def from_region(cls, region, raster, parent=None):
        return cls(parent=parent, region=region, raster=raster)

    def __init__(
        self,
        plan_path=None,
        images=None,
        cifs=None,
        active_xy=None,
        parent=None,
        *,
        neighbor_xy=None,
        region=None,
        raster=None,
    ):
        super().__init__(parent)
        self.region = region if region is not None else StitchedRegion(plan_path, images, cifs, active_xy, neighbor_xy)
        self.setWindowTitle("Межкадровая правка металла и переходов")
        self.resize(1000, 700)
        layout = QVBoxLayout(self)
        tile_names = ", ".join(f"{s.tile.catalog_xy[0]}_{s.tile.catalog_xy[1]}" for s in self.region.sources)
        layout.addWidget(QLabel(f"Ревизия сшивки {self.region.plan.revision} · Кадры {tile_names}"))
        row = QHBoxLayout()
        layout.addLayout(row)
        tools = QComboBox()
        for label, tool in (
            ("Выбор", EditorTool.SELECT),
            ("Полигон", EditorTool.ADD_POLYGON),
            ("Кисть", EditorTool.BRUSH),
            ("Трасса", EditorTool.TRACE_PEN),
            ("Переход", EditorTool.ADD_VIA),
            ("Переместить вершину", EditorTool.MOVE_VERTEX),
            ("Удалить полигон", EditorTool.DELETE_POLYGON),
        ):
            tools.addItem(label, tool.value)
        row.addWidget(tools)
        self.editor = PolygonEditorView(self, scene=_RegisteredScene())
        self.editor.set_image(cv2.cvtColor(self.region.raster() if raster is None else raster, cv2.COLOR_RGB2BGR))
        self.editor.set_polygons(self.region.initial)
        self.editor.set_polygon_create_mode(PolygonCreateMode.POINTS)
        tools.currentIndexChanged.connect(lambda: self.editor.set_tool(EditorTool(tools.currentData())))
        width = QSpinBox()
        width.setRange(2, 1024)
        width.setSuffix(" px")
        width.setValue(12)
        width.valueChanged.connect(self.editor.set_trace_width)
        width.valueChanged.connect(self.editor.set_brush_thickness)
        row.addWidget(width)
        height = QSpinBox()
        height.setRange(1, 1024)
        height.setSuffix(" px")
        height.setValue(width.value())
        height.setToolTip("Высота перехода")
        width.setToolTip("Ширина инструмента")
        width.setMinimum(1)

        def resize_via():
            self.editor.set_via_size(width.value(), height.value())

        width.valueChanged.connect(resize_via)
        height.valueChanged.connect(resize_via)
        resize_via()
        height.hide()
        tools.currentIndexChanged.connect(lambda: height.setVisible(tools.currentData() == EditorTool.ADD_VIA.value))
        row.addWidget(height)
        for title, action in (("Отменить", self.editor.undo), ("Повторить", self.editor.redo)):
            button = QPushButton(title)
            button.clicked.connect(action)
            row.addWidget(button)
        row.addStretch()
        publish = QPushButton("Экспортировать версию CIF…")
        publish.clicked.connect(self._export)
        row.addWidget(publish)
        from contour.ui.topology_panel import TopologyPanel

        canvas = QHBoxLayout()
        layout.addLayout(canvas, 1)
        canvas.addWidget(self.editor, 1)
        self.inspection = TopologyPanel(self.editor, lambda: f"{self.region.plan.id}@{self.region.plan.revision}")
        self.inspection.setMaximumWidth(360)
        self.inspection.hide()
        canvas.addWidget(self.inspection)
        inspect = QPushButton("Аномалии топологии")
        inspect.setCheckable(True)
        inspect.toggled.connect(self.inspection.setVisible)
        row.addWidget(inspect)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        QTimer.singleShot(0, self.editor.fit_to_view)

    def _export(self):
        directory = QFileDialog.getExistingDirectory(self, "Каталог для новой версии CIF")
        if not directory:
            return
        try:
            output = self.region.export(self.editor.get_polygons(), Path(directory))
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
        else:
            self.status.setText(f"Сохранена версия: {output}")
