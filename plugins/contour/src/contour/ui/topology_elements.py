"""Functional cell placements on Contour's frame-local canvas."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

from PyQt6.QtCore import QEvent, QIODevice, QRect, QRectF, QSaveFile, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QRubberBand,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from shapely import box

from contour.application.topology_catalog import decode_catalog, encode_catalog, frame_identity
from contour.topology_evidence import CellInstance, FunctionPin, transfer_pins


class ElementsPanel(QScrollArea):
    changed = pyqtSignal()

    def __init__(self, editor, current_frame, parent=None):
        super().__init__(parent)
        self.editor, self.current_frame = editor, current_frame
        self.placements = defaultdict(list)
        self.ports = defaultdict(list)
        self.functions = {}
        self._frame = self._identity = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cell-search")
        self.stop = Event()
        self.job = None
        self.poll = QTimer(self)
        self.poll.setInterval(70)
        self.poll.timeout.connect(self._receive)
        stop, pool = self.stop, self.pool
        self.destroyed.connect(lambda: (stop.set(), pool.shutdown(wait=False, cancel_futures=True)))
        self.tool = None
        self.anchor = None
        self._editor_viewport = editor.viewport()
        self.rubber = QRubberBand(QRubberBand.Shape.Rectangle, self._editor_viewport)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.formula = QLineEdit()
        self.formula.setPlaceholderText("Y = !A")
        self.template = QComboBox()
        self.pin_name = QLineEdit()
        self.pin_role = QComboBox()
        for label, role in (
            ("Вход", "input"),
            ("Выход", "output"),
            ("Двунаправленный", "inout"),
            ("Питание", "power"),
            ("Земля", "ground"),
        ):
            self.pin_role.addItem(label, role)
        self.pin_layer = QComboBox()
        self.pin_layer.addItems(["M1", "M2"])
        self.instances = QListWidget()
        self.instances.itemDoubleClicked.connect(self._locate)
        content = QWidget()
        self.setWidgetResizable(True)
        self.setWidget(content)
        layout = QVBoxLayout(content)
        form = QFormLayout()
        form.addRow("Функция", self.formula)
        form.addRow("Образец", self.template)
        layout.addLayout(form)
        for label, mode in (("Выделить новый образец", "capture"), ("Разместить экземпляр", "place")):
            button = QPushButton(label)
            button.clicked.connect(lambda _, m=mode: self._arm(m))
            layout.addWidget(button)
        layout.addWidget(self.instances)
        self.search_limit = QSpinBox()
        self.search_limit.setRange(1, 1000000)
        self.search_limit.setValue(10000)
        form.addRow("Лимит аналогов", self.search_limit)
        self.search_button = QPushButton("Найти аналогичные элементы")
        self.search_button.clicked.connect(self._search)
        layout.addWidget(self.search_button)
        form = QFormLayout()
        form.addRow("Вывод", self.pin_name)
        form.addRow("Роль", self.pin_role)
        form.addRow("Слой", self.pin_layer)
        layout.addLayout(form)
        port = QPushButton("Указать вывод на кадре")
        port.clicked.connect(lambda: self._arm("pin"))
        layout.addWidget(port)
        for label, action in (("Сохранить библиотеку…", self._save), ("Загрузить библиотеку…", self._load)):
            button = QPushButton(label)
            button.clicked.connect(action)
            layout.addWidget(button)
        layout.addWidget(self.status)
        self._editor_viewport.installEventFilter(self)
        editor.geometryReplaced.connect(self._reload)
        editor.polygonsEdited.connect(self.stop.set)

    def frame_key(self):
        frame = self.current_frame()
        if self._frame != frame:
            self._identity = frame_identity(frame)
            self._frame = frame
        return self._identity

    @property
    def cells(self):
        return tuple(self.placements.get(self.frame_key(), ()))

    @property
    def pins(self):
        return tuple(self.ports.get(self.frame_key(), ()))

    def _arm(self, mode):
        if not self.current_frame():
            self.status.setText("Откройте кадр")
            return
        if mode == "capture" and not self.formula.text().strip():
            self.status.setText("Введите функцию элемента")
            return
        if mode == "place" and self.template.currentIndex() < 0:
            self.status.setText("Выберите геометрический образец")
            return
        if mode == "pin" and (self.instances.currentRow() < 0 or not self.pin_name.text().strip()):
            self.status.setText("Выберите экземпляр и введите имя вывода")
            return
        self.tool = mode
        self.status.setText("Укажите вывод на кадре" if mode == "pin" else "Обведите ячейку прямоугольником")

    def _reload(self):
        self.stop.set()
        self.tool = self.anchor = None
        self.rubber.hide()
        self.instances.clear()
        for cell in self.cells:
            self.instances.addItem(f"{self.functions[cell.template]} · {cell.instance}")

    def showEvent(self, event):
        self._reload()
        super().showEvent(event)

    def _locate(self):
        row = self.instances.currentRow()
        if 0 <= row < len(self.cells):
            x1, y1, x2, y2 = self.cells[row].bounds.bounds
            self.editor.fitInView(
                QRectF(x1, y1, x2 - x1, y2 - y1).adjusted(-8, -8, 8, 8), Qt.AspectRatioMode.KeepAspectRatio
            )

    def eventFilter(self, obj, event):
        if obj is not self._editor_viewport:
            return super().eventFilter(obj, event)
        if not self.isVisible() or not self.tool:
            return False
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self.anchor = event.position().toPoint()
            if self.tool != "pin":
                self.rubber.setGeometry(QRect(self.anchor, self.anchor))
                self.rubber.show()
            return True
        if self.anchor is None:
            return False
        if kind == QEvent.Type.MouseMove:
            self.rubber.setGeometry(QRect(self.anchor, event.position().toPoint()).normalized())
            return True
        if kind != QEvent.Type.MouseButtonRelease or event.button() != Qt.MouseButton.LeftButton:
            return False
        a = self.editor.mapToScene(self.anchor)
        b = self.editor.mapToScene(event.position().toPoint())
        self.anchor = None
        self.rubber.hide()
        if self.tool == "pin":
            row = self.instances.currentRow()
            if row < 0:
                return True
            cell = self.cells[row]
            from shapely import Point

            if not cell.bounds.covers(Point(b.x(), b.y())):
                self.status.setText("Укажите точку в выбранном экземпляре")
                return True
            pin = FunctionPin(
                cell.instance,
                self.pin_name.text().strip(),
                self.pin_role.currentData(),
                self.pin_layer.currentText(),
                (b.x(), b.y()),
            )
            ports = self.ports[self.frame_key()]
            ports[:] = [p for p in ports if (p.instance, p.name) != (pin.instance, pin.name)]
            ports.append(pin)
        else:
            bounds = box(min(a.x(), b.x()), min(a.y(), b.y()), max(a.x(), b.x()), max(a.y(), b.y()))
            if bounds.area <= 0:
                return True
            if self.tool == "capture":
                template = uuid4().hex
                label = self.formula.text().strip()
                self.functions[template] = label
                self.template.addItem(f"{label} · {len(self.functions)}", template)
                self.template.setCurrentIndex(self.template.count() - 1)
            else:
                template = self.template.currentData()
            items = self.placements[self.frame_key()]
            items.append(CellInstance(template, f"U{len(items) + 1}", bounds))
        self._reload()
        self.instances.setCurrentRow(len(self.cells) - 1)
        self.changed.emit()
        self.status.setText("Сохранено в текущей рабочей области")
        return True

    def _search(self):
        if self.job is not None:
            self.stop.set()
            return
        template = self.template.currentData()
        exemplar = next((c for c in self.cells if c.template == template), None)
        if exemplar is None:
            self.status.setText("Разместите образец на этом кадре")
            return
        from contour.application.topology_inspection import geometry_layers
        from contour.topology_evidence import find_cell_instances

        polygons = self.editor.get_polygons()
        limit = self.search_limit.value()
        self.job_frame = self.frame_key()
        self.job_exemplar = exemplar
        self.job_pins = self.pins
        self.stop.clear()

        def find():
            return find_cell_instances(
                geometry_layers(polygons, "M1"), exemplar, limit=limit, cancelled=self.stop.is_set
            )

        self.job = self.pool.submit(find)
        self.search_button.setText("Остановить поиск")
        self.poll.start()

    def _receive(self):
        if not self.job.done():
            return
        self.poll.stop()
        future, self.job = self.job, None
        self.search_button.setText("Найти аналогичные элементы")
        if self.stop.is_set() or self.job_frame != self.frame_key():
            self.status.setText("Поиск остановлен")
            return
        try:
            matches = future.result()
        except Exception as exc:
            self.status.setText(f"Ошибка поиска: {exc}")
            return
        entries = self.placements[self.frame_key()]
        seen = {(c.template, c.bounds.bounds) for c in entries}
        names = {c.instance for c in entries}
        count, serial = 0, len(entries) + 1
        for c in matches:
            key = c.template, c.bounds.bounds
            if key not in seen:
                while f"U{serial}" in names:
                    serial += 1
                peer = CellInstance(c.template, f"U{serial}", c.bounds, c.orientation)
                entries.append(peer)
                self.ports[self.job_frame].extend(transfer_pins(self.job_exemplar, peer, self.job_pins))
                serial += 1
                seen.add(key)
                count += 1
        self._reload()
        if count:
            self.changed.emit()
        self.status.setText(f"Добавлено экземпляров: {count}")

    def _save(self):
        name, _ = QFileDialog.getSaveFileName(self, "Библиотека функций и экземпляров", "", "JSON (*.json)")
        if name:
            data = encode_catalog(self.functions, self.placements, self.ports)
            file = QSaveFile(name)
            if not file.open(QIODevice.OpenModeFlag.WriteOnly) or file.write(data) != len(data) or not file.commit():
                self.status.setText(file.errorString())
                return
            self.status.setText(f"Сохранено · {Path(name).name}")

    def _load(self):
        name, _ = QFileDialog.getOpenFileName(self, "Библиотека функций и экземпляров", "", "JSON (*.json)")
        if name:
            try:
                functions, placed, ports = decode_catalog(Path(name).read_bytes())
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                self.status.setText(f"Ошибка загрузки: {exc}")
                return
            self.functions, self.placements, self.ports = functions, placed, ports
            self.template.clear()
            for idx, (template, fn) in enumerate(functions.items(), 1):
                self.template.addItem(f"{fn} · {idx}", template)
            self._reload()
            self.changed.emit()
