"""Floating matrix window: same paint path as the tab matrix, own layer/fill selectors."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .matrix_view import MatrixLegendWidget, MatrixListWidget
from .ui_constants import GRID_MATRIX_FILL_DIRT, GRID_MATRIX_FILL_ERRORS


class MatrixDetachedWindow(QDialog):
    """One extra matrix of the current run; selection and fill mode are local to this window."""

    closed = pyqtSignal(object)
    selectionChanged = pyqtSignal(object, str)
    fillModeChanged = pyqtSignal(object, str)
    recordActivated = pyqtSignal(object, object)  # window, record

    def __init__(self, translate, *, parent=None) -> None:
        super().__init__(parent)
        self._t = translate
        self._tab_widget = None
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.resize(900, 700)
        self.setWindowTitle(self._t("matrix_window.title"))

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        header = QWidget(self)
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        layer_row = QWidget(header)
        layer_layout = QHBoxLayout(layer_row)
        layer_layout.setContentsMargins(0, 0, 0, 0)
        layer_layout.setSpacing(6)
        self.layer_label = QLabel(self._t("grid_matrix_layer.label"), layer_row)
        layer_layout.addWidget(self.layer_label)
        self.layer_combo = QComboBox(layer_row)
        layer_layout.addWidget(self.layer_combo, stretch=1)
        header_layout.addWidget(layer_row)

        fill_row = QWidget(header)
        fill_layout = QHBoxLayout(fill_row)
        fill_layout.setContentsMargins(0, 0, 0, 0)
        fill_layout.setSpacing(6)
        self.fill_label = QLabel(self._t("grid_matrix_fill.label"), fill_row)
        fill_layout.addWidget(self.fill_label)
        self.fill_combo = QComboBox(fill_row)
        self.fill_combo.addItem(self._t("grid_matrix_fill.errors"), GRID_MATRIX_FILL_ERRORS)
        self.fill_combo.addItem(self._t("grid_matrix_fill.dirt"), GRID_MATRIX_FILL_DIRT)
        self.fill_combo.setToolTip(self._t("grid_matrix_fill.hint"))
        fill_layout.addWidget(self.fill_combo, stretch=1)
        header_layout.addWidget(fill_row)

        self.legend = MatrixLegendWidget(header)
        header_layout.addWidget(self.legend)
        root.addWidget(header)

        self.matrix_view = MatrixListWidget(self)
        self.matrix_view.set_grid_inspection_visual_mode(True)
        # Detached windows share the process RAM budget; keep a smaller tile cache.
        self.matrix_view.set_tile_cache_budget_factor(0.25)
        self.legend.set_scale_info(self.matrix_view.color_scale_info())
        root.addWidget(self.matrix_view, stretch=1)
        self.layer_combo.currentIndexChanged.connect(self._on_layer_changed)
        self.fill_combo.currentIndexChanged.connect(self._on_fill_changed)
        self.matrix_view.colorScaleChanged.connect(self.legend.set_scale_info)
        self.matrix_view.recordActivated.connect(self._on_record_activated)

    def set_tab_widget(self, widget) -> None:
        self._tab_widget = widget

    def tab_widget(self):
        return self._tab_widget

    def selection(self) -> str:
        return str(self.layer_combo.currentData() or "")

    def set_selection(self, selection: str) -> None:
        index = self.layer_combo.findData(str(selection or ""))
        if index < 0:
            return
        if self.layer_combo.currentIndex() != index:
            blocker = self.layer_combo.blockSignals(True)
            self.layer_combo.setCurrentIndex(index)
            self.layer_combo.blockSignals(blocker)

    def fill_mode(self) -> str:
        return str(self.fill_combo.currentData() or GRID_MATRIX_FILL_ERRORS)

    def set_fill_mode(self, mode: str) -> None:
        normalized = GRID_MATRIX_FILL_DIRT if str(mode or "") == GRID_MATRIX_FILL_DIRT else GRID_MATRIX_FILL_ERRORS
        index = self.fill_combo.findData(normalized)
        if index < 0:
            return
        if self.fill_combo.currentIndex() != index:
            blocker = self.fill_combo.blockSignals(True)
            self.fill_combo.setCurrentIndex(index)
            self.fill_combo.blockSignals(blocker)
        self.matrix_view.set_grid_matrix_fill_mode(normalized, refresh=True)

    def populate_layers(self, items: list[tuple[str, str]], *, current: str = "") -> None:
        """``items``: (label, data). ``current`` selects matching data when present."""

        blocker = self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        for label, data in items:
            self.layer_combo.addItem(str(label), str(data))
        if current:
            index = self.layer_combo.findData(str(current))
            if index >= 0:
                self.layer_combo.setCurrentIndex(index)
        elif self.layer_combo.count():
            self.layer_combo.setCurrentIndex(0)
        self.layer_combo.blockSignals(blocker)

    def retranslate(self, translate) -> None:
        self._t = translate
        self.setWindowTitle(self._t("matrix_window.title"))
        self.layer_label.setText(self._t("grid_matrix_layer.label"))
        self.fill_label.setText(self._t("grid_matrix_fill.label"))
        current_fill = self.fill_mode()
        blocker = self.fill_combo.blockSignals(True)
        self.fill_combo.clear()
        self.fill_combo.addItem(self._t("grid_matrix_fill.errors"), GRID_MATRIX_FILL_ERRORS)
        self.fill_combo.addItem(self._t("grid_matrix_fill.dirt"), GRID_MATRIX_FILL_DIRT)
        index = self.fill_combo.findData(current_fill)
        if index >= 0:
            self.fill_combo.setCurrentIndex(index)
        self.fill_combo.setToolTip(self._t("grid_matrix_fill.hint"))
        self.fill_combo.blockSignals(blocker)

    def _on_layer_changed(self, *_args) -> None:
        self.selectionChanged.emit(self, self.selection())

    def _on_fill_changed(self, *_args) -> None:
        mode = self.fill_mode()
        self.matrix_view.set_grid_matrix_fill_mode(mode, refresh=True)
        self.fillModeChanged.emit(self, mode)

    def _on_record_activated(self, record) -> None:
        self.recordActivated.emit(self, record)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.closed.emit(self)
        super().closeEvent(event)
