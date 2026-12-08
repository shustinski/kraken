"""Quarter-loop review on Kraken's shared frame matrix."""

from __future__ import annotations

import logging
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kraken_core.frame_matrix.qt import FrameCellData, FrameMatrixWidget
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt, QTimer
from PyQt6.QtGui import QColor, QPen
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from cartograph.application.quartets import QuartetResult, refresh_quartet_files, save_closure_table
from cartograph.domain.coordinates import GridCoordinate, Translation2D
from cartograph.domain.errors import GridLoadError

from .seam_editor import SeamEditor


class QuartetTable(QAbstractTableModel):
    headers = ("Координаты", "Δ, пкс")

    def __init__(self, parent):
        super().__init__(parent)
        self.blocks: list[QuartetResult] = []
        self.by_origin = {}
        self.by_seam = defaultdict(list)

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.blocks)

    def columnCount(self, parent=None):
        return len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role == Qt.ItemDataRole.BackgroundRole and self.blocks[index.row()].edits:
            return QColor("#287447")
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.UserRole):
            block = self.blocks[index.row()]
            center = block.solution.center
            if index.column() == 0:
                if role == Qt.ItemDataRole.UserRole:
                    return center.row * block.shape[0] + center.col
                return f"({center.row}, {center.col})"
            delta = block.closure()
            value = delta.magnitude if delta else None
            if isinstance(value, float) and role == Qt.ItemDataRole.DisplayRole:
                return f"{value:.2f}"
            return value if value is not None else ("—" if role == Qt.ItemDataRole.DisplayRole else -1.0)
        return None

    def append(self, block):
        row = len(self.blocks)
        self.beginInsertRows(QModelIndex(), row, row)
        self.by_origin[block.solution.center] = row
        for key in block.keys.values():
            self.by_seam[key].append(row)
        self.blocks.append(block)
        self.endInsertRows()


class ClosureMatrix(FrameMatrixWidget):
    """One Kraken matrix cell per complete quartet, keyed by its top-left frame."""

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.set_visual_modes("status", "quality")
        self.set_status_colors({"manual": "#2682ff", "auto": "#46515c"})

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self.zoom_factor() >= self.CELLS_LOD:
            return
        # At overview LOD the shared widget renders photo aggregates. This layer
        # has one diagnostic color per quartet, including isolated early results.
        painter.save()
        bounds = self.sceneRect().intersected(rect)
        for cell in self.cell_visuals():
            area = self.scene_rect_for_frame(cell.x, cell.y)
            if area.intersects(bounds):
                painter.fillRect(area, cell.fill)
                if cell.border == QColor("#2682ff"):
                    pen = QPen(cell.border)
                    pen.setCosmetic(True)
                    painter.setPen(pen)
                    painter.drawRect(area)
        pitch_x, pitch_y = self.cell_pitch()
        if min(pitch_x, pitch_y) * self.zoom_factor() >= 4:
            pen = QPen(QColor(115, 140, 162, 70))
            pen.setCosmetic(True)
            painter.setPen(pen)
            for col in range(
                max(0, int(bounds.left() / pitch_x)), min(self.matrix_width, int(bounds.right() / pitch_x)) + 1
            ):
                painter.drawLine(int(col * pitch_x), int(bounds.top()), int(col * pitch_x), int(bounds.bottom()))
            for row in range(
                max(0, int(bounds.top() / pitch_y)), min(self.matrix_height, int(bounds.bottom() / pitch_y)) + 1
            ):
                painter.drawLine(int(bounds.left()), int(row * pitch_y), int(bounds.right()), int(row * pitch_y))
        painter.restore()

    def show_blocks(self, blocks):
        cells = []
        for block in blocks:
            center = block.solution.center
            residual = block.closure()
            magnitude = residual.magnitude if residual is not None else None
            payload = {} if magnitude is None else {"quality": 1 - min(magnitude / 32, 1)}
            label = "—" if magnitude is None else f"{magnitude:.1f}"
            note = " · ручная правка" if block.edits else ""
            cells.append(
                FrameCellData(
                    center.col + 1,
                    center.row + 1,
                    status="manual" if block.edits else "auto",
                    label=label,
                    tooltip=f"({center.row}, {center.col}): {label} пкс{note}",
                    payload=payload,
                )
            )
        if cells:
            w, h = block.shape
            if (self.matrix_width, self.matrix_height) != (max(1, w - 1), max(1, h - 1)):
                self.set_matrix_size(max(1, w - 1), max(1, h - 1))
            self.update_cells(cells)


class DisplacementMap(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Матрица невязок 2×2")
        self.resize(820, 620)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Замыкание четвёрки: зелёный — 0, красный — от 32 пкс, серый — нет измерения."))
        layout.addWidget(QLabel("Синяя рамка — ручная правка стыка. Выберите четвёрку для проверки."))
        self.matrix = ClosureMatrix(self)
        self.matrix.hide()
        self.pending = QLabel("Чтение размеров слоя…")
        layout.addWidget(self.pending)
        layout.addWidget(self.matrix)
        fit = QPushButton("Вся матрица")
        fit.clicked.connect(self.matrix.zoom_to_fit)
        layout.addWidget(fit)

    def set_shape(self, shape):
        self.matrix.set_matrix_size(max(1, shape[0] - 1), max(1, shape[1] - 1))
        self.pending.setText(f"Матрица {self.matrix.matrix_width} × {self.matrix.matrix_height} · ожидание измерений")
        self.matrix.show()
        self.matrix.zoom_to_fit()


class EditedRowDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        color = index.data(Qt.ItemDataRole.BackgroundRole)
        if color is None:
            super().paint(painter, option, index)
            return
        painter.save()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.fillRect(option.rect, color.lighter(120) if selected else color)
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(
            option.rect.adjusted(6, 0, -6, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            str(index.data(Qt.ItemDataRole.DisplayRole)),
        )
        painter.restore()


class QuartetResults(QWidget):

    def __init__(self, parent):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.model = QuartetTable(self)
        self.undo_stack = []
        self._dirty = {}
        self._batch_active = True
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cartograph-save")
        self._saving = None
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self.flush)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(Qt.ItemDataRole.UserRole)
        self.status = QLabel("Подготовка расчёта…")
        layout.addWidget(self.status)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(1, Qt.SortOrder.DescendingOrder)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setMinimumWidth(240)
        self.table.setItemDelegate(EditedRowDelegate(self.table))
        self.table.clicked.connect(self.open_row)
        self.table.activated.connect(self.open_row)
        self.waiting = QLabel("Первые значения появятся после измерения четырёх стыков.")
        layout.addWidget(self.waiting)
        self.editor = SeamEditor(self)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.editor)
        self.split.addWidget(self.table)
        self.split.setSizes([660, 320])
        self.split.setStretchFactor(0, 2)
        self.split.setStretchFactor(1, 1)
        layout.addWidget(self.split, 1)
        self.editor.navigate.connect(self.navigate)
        self.editor.hide()
        self.editor.stepRequested.connect(self.step)
        self.editor.undoRequested.connect(self.undo)
        self.map = DisplacementMap(self)
        self.map.matrix.selectionChanged.connect(self.map_selection)
        self.map.matrix.frameActivated.connect(lambda x, y: self.open_origin(GridCoordinate(y - 1, x - 1)))
        controls = QHBoxLayout()
        for label, action in (("Матрица невязок", self.open_map), ("Сохранить таблицу CSV", self.export)):
            button = QPushButton(label)
            button.clicked.connect(action)
            controls.addWidget(button)
        layout.addLayout(controls)

    def navigate(self, step):
        row = self.table.currentIndex().row() + step
        if 0 <= row < self.proxy.rowCount():
            self.open_row(self.proxy.index(row, 0))

    def prepare(self, shape, paths, nominal):
        self.map.set_shape(shape)
        try:
            self.editor.prepare(paths, nominal)
        except (OSError, ValueError, GridLoadError) as exc:
            self.waiting.setText(str(exc))
        main = self.window()
        bounds = main.screen().availableGeometry()
        right = main.frameGeometry().right() + 8
        if not self.map.isVisible() and bounds.right() - right >= 420:
            self.map.resize(min(700, bounds.right() - right), min(620, bounds.height()))
            self.map.move(right, main.frameGeometry().top())
            self.open_map()

    def map_selection(self, selection):
        coords = iter(selection.coordinates())
        first = next(coords, None)
        if first is not None and next(coords, None) is None:
            x, y = first
            self.open_origin(GridCoordinate(y - 1, x - 1))
            if GridCoordinate(y - 1, x - 1) in self.model.by_origin:
                self.window().activateWindow()

    def open_origin(self, origin):
        row = self.model.by_origin.get(origin)
        if row is not None:
            self.table.selectRow(self.proxy.mapFromSource(self.model.index(row, 0)).row())
            try:
                self.editor.open_block(self.model.blocks[row])
            except (OSError, GridLoadError) as exc:
                QMessageBox.warning(self, "Cartograph", str(exc))

    def open_row(self, index):
        row = self.proxy.mapToSource(index).row()
        self.open_origin(self.model.blocks[row].solution.center)

    def open_map(self):
        self.map.show()
        self.map.matrix.show_blocks(self.model.blocks)
        self.map.matrix.zoom_to_fit()
        self.map.raise_()

    def append(self, block):
        # A queued worker result may predate a keyboard edit in an adjacent block.
        edits = block.store.edits(block.keys)
        if edits != block.edits:
            block = block.revised(edits)
            self._dirty[block.solution.center] = block
        self.model.append(block)
        if self.model.rowCount() == 1:
            self.waiting.hide()
            self.open_origin(block.solution.center)
        if self.map.isVisible():
            self.map.matrix.show_blocks([block])
        self.map.pending.setText(
            f"Матрица {block.shape[0] - 1} × {block.shape[1] - 1} · рассчитано {self.model.rowCount()}"
        )

    def step(self, origin, pair, dx, dy):
        block = self.model.blocks[self.model.by_origin[origin]]
        old = block.edits.get(pair)
        base = self.editor.value
        if self.change(block, pair, Translation2D(base.dx + dx, base.dy + dy)):
            self.undo_stack.append((origin, pair, old))

    def undo(self):
        if self.undo_stack:
            origin, pair, previous = self.undo_stack[-1]
            if self.change(self.model.blocks[self.model.by_origin[origin]], pair, previous):
                self.undo_stack.pop()

    def change(self, block, pair, value):
        key = block.keys[pair]
        try:
            block.store.write_edit(key, value)
        except (sqlite3.Error, OSError) as exc:
            QMessageBox.warning(self, "Правка не сохранена", str(exc))
            return False
        changed = []
        previous = {}
        for row in self.model.by_seam[key]:
            current = self.model.blocks[row]
            edits = dict(current.edits)
            if value is None:
                edits.pop(pair, None)
            else:
                edits[pair] = value
            previous[current.solution.center] = current.closure()
            revised = current.revised(edits)
            self.model.blocks[row] = revised
            self.model.dataChanged.emit(self.model.index(row, 0), self.model.index(row, self.model.columnCount() - 1))
            changed.append(revised)
            self._dirty[revised.solution.center] = revised
        if self.map.isVisible():
            self.map.matrix.show_blocks(changed)
        self.editor.block = self.model.blocks[self.model.by_origin[self.editor.block.solution.center]]
        self.editor.update_positions()
        labels = []
        for item in changed:
            center = item.solution.center
            delta = item.closure()
            before = previous[center]
            was = "—" if before is None else f"{before.magnitude:.2f}"
            labels.append(
                f"({center.row}, {center.col}): {was} → "
                + ("нет измерения" if delta is None else f"{delta.magnitude:.2f} пкс")
            )
        self.status.setText("Невязки после правки: " + " · ".join(labels))
        self.editor.neighbors.setText(self.status.text())
        self._save_timer.start(600)
        return True

    def batch_finished(self):
        self._batch_active = False
        self.flush()

    def flush(self):
        if self._batch_active:
            return
        if self._saving is not None:
            if not self._saving.done():
                self._save_timer.start(200)
                return
            try:
                self._saving.result()
            except Exception as exc:
                logging.getLogger(__name__).exception("Cannot update quartet exports")
                self.status.setText(f"Правка стыка сохранена. Не удалось обновить файлы результата: {exc}")
            self._saving = None
        if self._dirty:
            self._saving = self._writer.submit(
                refresh_quartet_files, tuple(self._dirty.values()), tuple(self.model.blocks)
            )
            self._dirty.clear()
            self._save_timer.start(200)

    def finishing_exports(self):
        self.flush()
        return self._saving is not None or bool(self._dirty)

    def export(self):
        name, _ = QFileDialog.getSaveFileName(self, "Сохранить невязки", "невязки.csv", "CSV (*.csv)")
        if name:
            try:
                save_closure_table(
                    Path(name),
                    (
                        self.model.blocks[self.proxy.mapToSource(self.proxy.index(i, 0)).row()]
                        for i in range(self.proxy.rowCount())
                    ),
                )
            except (OSError, GridLoadError) as exc:
                QMessageBox.warning(self, "Cartograph", str(exc))
