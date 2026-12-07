"""Select a functional cell on the displayed mosaic and review its copies across blocks."""

from __future__ import annotations

from queue import Empty, SimpleQueue

from PyQt6.QtCore import QEvent, QIODevice, QRect, QSaveFile, Qt
from PyQt6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QRubberBand, QWidget
from shapely import box


class MosaicCellControls(QWidget):
    def __init__(self, review):
        super().__init__(review)
        self.review = review
        self.image = review.viewer.image
        self.rubber = QRubberBand(QRubberBand.Shape.Rectangle, self.image)
        self.anchor = self.bounds = self.first_corner = None
        self.updates = SimpleQueue()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.function = QLineEdit()
        self.function.setPlaceholderText("Y = !A")
        row.addWidget(QLabel("Функция"))
        row.addWidget(self.function)
        self.pick = QPushButton("Выделить образец")
        self.pick.setCheckable(True)
        self.pick.toggled.connect(self._pick)
        row.addWidget(self.pick)
        self.find = QPushButton("Найти на слое")
        self.find.clicked.connect(self._start)
        row.addWidget(self.find)
        self.instances = QComboBox()
        self.instances.setPlaceholderText("Экземпляры")
        self.instances.setMinimumContentsLength(12)
        self.instances.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.instances.activated.connect(self._locate)
        row.addWidget(self.instances)
        store = QPushButton("Сохранить…")
        store.setToolTip("Сохранить экземпляры этой реализации и её функцию")
        store.clicked.connect(self._save)
        row.addWidget(store)
        self.image.installEventFilter(self)

    def _pick(self, enabled):
        self.anchor = self.first_corner = None
        self.rubber.hide()
        if enabled:
            self.review.trace_mode.setChecked(False)
            self.review.status.setText("Обведите образец или укажите два угла щелчками в разных блоках")

    def eventFilter(self, obj, event):
        if obj is not self.image or not self.pick.isChecked():
            return False
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            point = self.review.viewer.image_coordinate(event.position())
            if point:
                pos = event.position().toPoint()
                self.anchor = pos, point
                self.rubber.setGeometry(QRect(pos, pos))
                self.rubber.show()
            return True
        if self.anchor is None:
            return False
        pos, (start, col, row) = self.anchor
        if kind == QEvent.Type.MouseMove:
            self.rubber.setGeometry(QRect(pos, event.position().toPoint()).normalized())
            return True
        if kind == QEvent.Type.MouseButtonRelease:
            end = self.review.viewer.image_coordinate(event.position())
            self.anchor = None
            self.rubber.hide()
            if end:
                a, b = self.first_corner or start
                x, y = end[0]
                if abs(a - x) > 1 and abs(b - y) > 1:
                    self.pick.setChecked(False)
                    self.bounds = min(a, x), min(b, y), max(a, x), max(b, y)
                    self.review.viewer.mark_site(None, (box(*self.bounds),))
                    return True
                self.first_corner = (a, b)
                self.review.status.setText("Укажите противоположный угол. При необходимости переключите блок.")
            return True
        return False

    def _start(self):
        if self.bounds is None or not self.function.text().strip():
            self.review.status.setText("Введите функцию и выделите проверенный образец")
            return
        if self.review.future is not None:
            return
        self.pick.setChecked(False)
        self.instances.clear()
        self.active_function = self.function.text().strip()
        self.review.remove_cell_sites()
        self.review.status.setText("Идёт поиск аналогичных элементов по слою…")
        self.review.start_cells(self.bounds, self.active_function, self.updates)

    def drain(self):
        sites = []
        while True:
            try:
                number, cells, findings, function = self.updates.get_nowait()
            except Empty:
                break
            for cell in cells:
                self.instances.addItem(f"{function} · {cell.instance}", cell)
            sites.extend(findings)
            self.review.status.setText(f"Окон проверено: {number} · экземпляров: {self.instances.count()}")
        return sites

    def _locate(self, index):
        cell = self.instances.itemData(index)
        if cell and self.review.source:
            xy = cell.bounds.centroid.coords[0]
            col, row = self.review.source._owner(xy)
            self.review.viewer.column.setValue(col)
            self.review.viewer.row.setValue(row)
            self.review.viewer.mark_site(None, (cell.bounds,))
            self.review.viewer.refresh()

    def _save(self):
        if self.review.source is None or self.instances.count() == 0:
            self.review.status.setText("Сначала найдите экземпляры на слое")
            return
        from contour.application.topology_catalog import encode_catalog

        cells = [self.instances.itemData(i) for i in range(self.instances.count())]
        header = self.review.source.header
        version = f"{header['job_id']}/{header['plan_sha256']}"
        data = encode_catalog({c.template: self.active_function for c in cells}, {version: cells}, {})
        name, _ = QFileDialog.getSaveFileName(self, "Экземпляры на сшитом слое", "", "JSON (*.json)")
        if name:
            output = QSaveFile(name)
            if (
                not output.open(QIODevice.OpenModeFlag.WriteOnly)
                or output.write(data) != len(data)
                or not output.commit()
            ):
                self.review.status.setText(output.errorString())
            else:
                self.review.status.setText(f"Сохранено экземпляров: {len(cells)}")
