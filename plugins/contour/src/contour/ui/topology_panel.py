"""Local topology inspection on the existing Contour canvas."""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Event

from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from contour.application.topology_inspection import inspect_frame
from contour.graphics.tool_mode_logic import is_via_polygon
from contour.graphics.tools import EditorTool
from contour.graphics_items import _shapely_polygon_parts_to_path
from contour.topology_labels import FINDING_LABELS as _LABELS
from contour.topology_labels import describe_measurements


class TopologyPanel(QScrollArea):
    def __init__(self, editor, current_frame, parent=None, *, stitched_workspace=None):
        super().__init__(parent)
        self.editor = editor
        self.current_frame = current_frame
        self.stitched_workspace = stitched_workspace
        self.element_context = lambda: ((), ())
        self.inspection = None
        self.before_edit = None
        self.session = None
        self.traced_count = 0
        self.overlay = None
        self.previous_site = None
        self.layer_items = []
        self.frame_paths = {}
        self.verified_references = set()
        self.cancel = Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="contour-topology")
        pool = self.pool
        token = self.cancel
        self._active_token = [token]
        tokens = self._active_token

        def shutdown():
            tokens[0].set()
            pool.shutdown(wait=False, cancel_futures=True)

        self.destroyed.connect(shutdown)
        self.future: Future | None = None
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._receive)
        self.refresh = QTimer(self)
        self.refresh.setSingleShot(True)
        self.refresh.setInterval(250)
        self.refresh.timeout.connect(self._rescan)
        self.rescan_needed = False
        content = QWidget()
        self.setWidgetResizable(True)
        self.setWidget(content)
        layout = QVBoxLayout(content)
        self.versions = QLabel()
        self.versions.hide()
        layout.addWidget(self.versions)
        form = QFormLayout()
        self.gap = QDoubleSpinBox()
        self.bridge = QDoubleSpinBox()
        for field, default in ((self.gap, 4), (self.bridge, 3)):
            field.setRange(0.1, 10000)
            field.setValue(default)
            field.setSuffix(" px")
            field.valueChanged.connect(self.invalidate)
        form.addRow("Макс. разрыв", self.gap)
        form.addRow("Ширина перемычки", self.bridge)
        layout.addLayout(form)
        self.source = QComboBox()
        for key, label in (
            ("reference", "Образец A/B"),
            ("mask", "Маска металла"),
            ("second", "Смежный слой"),
            ("primary", "Металл для CIF переходов"),
            ("via", "Переходы для CIF металла"),
        ):
            self.source.addItem(label, key)
        self.file_button = QPushButton("Выбрать файл…")
        self.file_button.clicked.connect(lambda: self._choose(self.source.currentData()))
        self.file_button.setToolTip("Источник в пиксельных координатах текущего кадра")
        self.source.currentIndexChanged.connect(self._source_name)
        form.addRow(self.source, self.file_button)
        reset = QPushButton("Снять выбранный источник")
        reset.clicked.connect(self._unset_source)
        layout.addWidget(reset)
        if stitched_workspace:
            edit = QPushButton("Редактировать на стыке…")
            edit.clicked.connect(self._stitched)
            layout.addWidget(edit)
        self.show_reference = QCheckBox("Наложить образец")
        self.show_reference.toggled.connect(self._display)
        layout.addWidget(self.show_reference)
        self.verified = QCheckBox("Образец проверен оператором")
        self.verified.setEnabled(False)
        self.verified.clicked.connect(self._reference_verified)
        layout.addWidget(self.verified)
        self.show_layers = QCheckBox("Наложить подключённые слои")
        layout.addWidget(self.show_layers)
        self.layer_refresh = QTimer(self)
        self.layer_refresh.setSingleShot(True)
        self.layer_refresh.setInterval(60)
        self.layer_refresh.timeout.connect(self._draw_layers)
        self.show_layers.toggled.connect(self._draw_layers)
        editor.editorViewportChanged.connect(
            lambda _: self.layer_refresh.start() if self.show_layers.isChecked() else None
        )
        self.scan_button = QPushButton("Найти аномалии")
        self.scan_button.clicked.connect(self.scan)
        layout.addWidget(self.scan_button)
        self.results = QListWidget()
        self.results.currentRowChanged.connect(self._focus)
        layout.addWidget(self.results, 1)
        self.analog_button = QPushButton("Показать ближайший аналог")
        self.analog_button.setEnabled(False)
        self.analog_button.clicked.connect(self._toggle_analog)
        layout.addWidget(self.analog_button)
        self.preview_button = QPushButton("Показать предполагаемое изменение")
        self.preview_button.clicked.connect(self._preview)
        layout.addWidget(self.preview_button)
        self.verdict = QComboBox()
        self.verdict.addItems(["Требует просмотра", "Подтверждено оператором", "Штатная топология"])
        self.verdict.setToolTip("Решение оператора для выбранного результата текущей проверки")
        self.verdict.setEnabled(False)
        self.verdict.activated.connect(self._set_verdict)
        layout.addWidget(self.verdict)
        self.comparison = QLabel()
        layout.addWidget(self.comparison)
        self.trace_mode = QCheckBox("Локальная цепь")
        self.trace_mode.toggled.connect(self._trace_mode)
        layout.addWidget(self.trace_mode)
        self.limit = QSpinBox()
        self.limit.setRange(1, 10_000_000)
        self.limit.setValue(1000)
        form = QFormLayout()
        form.addRow("Лимит объектов", self.limit)
        layout.addLayout(form)
        self.resume = QPushButton("Продолжить обход")
        self.resume.clicked.connect(self._advance)
        layout.addWidget(self.resume)
        stop = QPushButton("Остановить")
        stop.clicked.connect(self._stop)
        layout.addWidget(stop)
        self.status = QLabel("Выберите кадр для проверки")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        editor.polygonsEdited.connect(self._edited)
        editor.geometryReplaced.connect(self.invalidate)
        editor.activePolygonChanged.connect(self._selected)

    def _stitched(self):
        from contour.application.stitched_edit import StitchedRegion

        try:
            args = self.stitched_workspace()
            if args:
                _, images, cifs, active = args
                neighbours = sorted(
                    (images.keys() & cifs.keys()) - {active},
                    key=lambda xy: ((xy[0] - active[0]) ** 2 + (xy[1] - active[1]) ** 2, xy),
                )
                neighbour = None
                if len(neighbours) > 1:
                    labels = ["Ближайший по сшивке", *(f"Кадр {x}, {y}" for x, y in neighbours)]
                    selected, ok = QInputDialog.getItem(self, "Участок стыка", "Соседний кадр", labels, 0, False)
                    if not ok:
                        return
                    if selected != labels[0]:
                        neighbour = neighbours[labels.index(selected) - 1]
                self.invalidate()

                def prepare(stop):
                    region = StitchedRegion(*args, neighbor_xy=neighbour)
                    return None if stop.is_set() else (region, region.raster())

                self._run("stitched", prepare)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def _source_name(self):
        from contour.application.topology_catalog import frame_versions

        try:
            versions = frame_versions(self.current_frame())
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.status.setText(f"Ошибка версий кадра: {exc}")
            versions = None
        self.versions.setVisible(bool(versions))
        if versions:
            image_id, vector_id = versions
            self.versions.setText(f"Кадр {image_id[:8]} · CIF {vector_id[:8] or 'отсутствует'}")
            self.versions.setToolTip(f"Версия кадра {image_id}\nВерсия CIF {vector_id or 'отсутствует'}")
        path = self.frame_paths.get((self.current_frame(), self.source.currentData()))
        reference = self.frame_paths.get((self.current_frame(), "reference"))
        self.verified.setEnabled(reference is not None)
        self.verified.setChecked((self.current_frame(), reference) in self.verified_references)
        has_history = self.source.currentData() == "reference" and self._history_path().is_file()
        self.file_button.setText(path.name if path else ("Выбрать версию CIF…" if has_history else "Выбрать файл…"))

    def _history_path(self):
        frame = Path(str(self.current_frame()))
        return frame.parent.parent / "history.json" if frame.parent.name == "images" else frame / "history.json"

    def _reference_verified(self, checked):
        frame = self.current_frame()
        key = (frame, self.frame_paths.get((frame, "reference")))
        if checked:
            self.verified_references.add(key)
        else:
            self.verified_references.discard(key)
        self.scan()

    def _unset_source(self):
        self.frame_paths.pop((self.current_frame(), self.source.currentData()), None)
        self.invalidate()

    def _choose(self, key):
        history = self._history_path()
        if key == "reference" and history.is_file():
            try:
                options = json.loads(history.read_text(encoding="utf-8"))
                labels = [f"{item['filename']} · {item['version_id']}" for item in options]
                local_file = "Выбрать другой CIF с диска…"
                label, ok = QInputDialog.getItem(
                    self, "Сравнение версий CIF", "Сравнить активный CIF с версией", [*labels, local_file], 0, False
                )
                if not ok:
                    return
                if label != local_file:
                    path = (history.parent / options[labels.index(label)]["path"]).resolve()
                    if path.parent != (history.parent / "history").resolve():
                        raise ValueError("Недопустимый путь к версии CIF")
                    self.frame_paths[(self.current_frame(), key)] = path
                    self.invalidate()
                    self.show_reference.setChecked(True)
                    self.scan()
                    return
            except (OSError, KeyError, TypeError, ValueError) as exc:
                self.status.setText(f"Ошибка истории CIF: {exc}")
                return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Источник в координатах текущего кадра",
            "",
            "Бинарная маска (*.png *.tif *.tiff *.bmp)" if key == "mask" else "CIF (*.cif)",
        )
        if path:
            self.frame_paths[(self.current_frame(), key)] = Path(path)
            self.invalidate()
            self.scan()

    def _stop(self):
        self.cancel.set()
        if self.future:
            self.future.cancel()
        self.timer.stop()
        self.future = None
        self.status.setText("Остановлено")

    def deactivate(self):
        self.refresh.stop()
        self.trace_mode.setChecked(False)
        self._stop()
        self._clear_overlay()
        self.comparison.clear()
        self._clear_layers()

    def invalidate(self, *_):
        self.refresh.stop()
        self._stop()
        self.inspection = self.session = None
        self.before_edit = None
        self.results.clear()
        self.comparison.clear()
        self._clear_overlay()
        self._clear_layers()
        self.status.setText("Запустите проверку текущей геометрии")
        self._source_name()

    def _edited(self):
        active = self.inspection is not None or self.future is not None
        previous = self.inspection or self.before_edit
        self.invalidate()
        self.before_edit = previous
        self.rescan_needed = self.rescan_needed or active
        if self.rescan_needed and self.isVisible():
            self.refresh.start()

    def showEvent(self, event):
        super().showEvent(event)
        if self.rescan_needed:
            self.refresh.start()

    def _rescan(self):
        if self.trace_mode.isChecked():
            self._selected(self.editor.scene().selected_polygon_id())
        else:
            self.scan()

    def _run(self, kind, work):
        self._stop()
        self.cancel = Event()
        self._active_token[0] = self.cancel
        self.job_kind = kind
        self.job_frame = self.current_frame()
        self.future = self.pool.submit(work, self.cancel)
        self.status.setText("Выполняется…")
        self.timer.start()

    def scan(self, _checked=False, *, trace_only=False):
        previous = self.before_edit
        self.invalidate()
        self.rescan_needed = False
        frame = self.current_frame()
        rect = self.editor.scene().main_image_rect()
        cells, pins = self.element_context()
        work = partial(
            inspect_frame,
            self.editor.get_polygons(),
            str(frame),
            rect.getCoords(),
            self.frame_paths.get((frame, "second")),
            self.frame_paths.get((frame, "reference")),
            self.gap.value(),
            self.bridge.value(),
            mask=self.frame_paths.get((frame, "mask")),
            reference_verified=self.verified.isChecked(),
            primary=self.frame_paths.get((frame, "primary")),
            via_file=self.frame_paths.get((frame, "via")),
            cells=tuple(cells),
            pins=tuple(pins),
            trace_only=trace_only,
            previous=previous,
        )
        self._run("index" if trace_only else "scan", work)

    def _receive(self):
        if self.job_frame != self.current_frame():
            self.invalidate()
            return
        if self.future is None or not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        try:
            result = future.result()
        except Exception as exc:
            self.status.setText(f"Ошибка проверки: {exc}")
            return
        if self.job_kind == "stitched":
            from contour.ui.stitched_edit import StitchedEditDialog

            if result is not None:
                dialog = StitchedEditDialog.from_region(*result, parent=self)
                dialog.exec()
                self.status.setText("Межкадровый редактор закрыт")
        elif self.job_kind == "preview":
            from contour.ui.topology_preview import comparison_pixmap

            if result is not None:
                message, bounds, before, after = result
                self.status.setText(message)
                self.comparison.setPixmap(comparison_pixmap(bounds, before, after))
        elif self.job_kind == "trace":
            self._highlight([self.inspection.index.objects[k].geometry for k in result.keys], "#66d9ff")
            self.traced_count = len(result.keys)
            self.resume.setEnabled(not result.complete)
            state = "Обход завершён" if result.complete else "Достигнут лимит. Можно продолжить обход"
            self.status.setText(f"{state} · {len(result.keys)} объектов в загруженной области")
        else:
            self.inspection = result
            self._draw_layers()
            for f in result.findings:
                self.results.addItem(f"{_LABELS.get(f.kind, f.kind)} · {f.layer} · {f.xy[0]:.1f}, {f.xy[1]:.1f}")
            self.status.setText(
                f"Находок: {len(result.findings)} · {Path(result.frame).name}"
                + ("" if self.frame_paths.get((self.job_frame, "second")) else " · смежный слой не задан")
            )
            self._display()
            if self.trace_mode.isChecked():
                self._selected(self.editor.scene().selected_polygon_id())

    def _clear_overlay(self):
        if self.previous_site is not None:
            self.editor.scene().removeItem(self.previous_site)
            self.previous_site = None
        if self.overlay is not None:
            self.editor.scene().removeItem(self.overlay)
            self.overlay = None

    def _clear_layers(self):
        self.layer_refresh.stop()
        for item in self.layer_items:
            self.editor.scene().removeItem(item)
        self.layer_items.clear()

    def _draw_layers(self):
        self._clear_layers()
        if not self.show_layers.isChecked() or self.inspection is None or not self.isVisible():
            return
        from shapely import box

        viewport = self.editor.mapToScene(self.editor.viewport().rect()).boundingRect()
        area = box(*viewport.getCoords())
        frame = self.current_frame()
        for key, layer, color in (("primary", "M1", "#76c48c"), ("second", "M2", "#779fed"), ("via", "via", "#ecc269")):
            if not self.frame_paths.get((frame, key)):
                continue
            path = QPainterPath()
            for obj in self.inspection.index.query(layer, area):
                if obj.key[1] == self.inspection.frame:
                    path.addPath(_shapely_polygon_parts_to_path(obj.geometry))
            pen = QPen(QColor(color))
            pen.setCosmetic(True)
            fill = QColor(color)
            fill.setAlpha(55)
            item = self.editor.scene().addPath(path, pen, fill)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setZValue(9000)
            self.layer_items.append(item)

    def _highlight(self, geometries, color):
        self._clear_overlay()
        path = QPainterPath()
        for geom in geometries:
            path.addPath(_shapely_polygon_parts_to_path(geom))
        if path.isEmpty():
            return
        pen = QPen(QColor(color))
        pen.setCosmetic(True)
        pen.setWidth(2)
        fill = QColor(color)
        fill.setAlpha(70)
        self.overlay = self.editor.scene().addPath(path, pen, fill)
        self.overlay.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.overlay.setZValue(10000)

    def _display(self):
        if self.show_reference.isChecked() and self.inspection:
            self._highlight(
                (g for shapes in self.inspection.reference_layers.values() for g in shapes.values()), "#bd94ff"
            )
        else:
            self._focus(self.results.currentRow(), center=False)

    def _focus(self, row, center=True):
        self.comparison.clear()
        item = self.results.item(row)
        self.verdict.setEnabled(item is not None)
        self.verdict.setCurrentIndex(item.data(Qt.ItemDataRole.UserRole) or 0 if item is not None else 0)
        self.analog_button.setText("Показать ближайший аналог")
        self.analog_button.setEnabled(
            bool(self.inspection and 0 <= row < len(self.inspection.analogs) and self.inspection.analogs[row])
        )
        if self.future is not None and self.job_kind == "preview":
            self._stop()
        if row < 0 or self.inspection is None:
            self._clear_overlay()
            return
        finding = self.inspection.findings[row]
        self._highlight([finding.patch], "#ffb140")
        if center:
            x1, y1, x2, y2 = finding.patch.bounds
            rect = QRectF(x1, y1, x2 - x1, y2 - y1).adjusted(-20, -20, 20, 20)
            self.editor.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        evidence = getattr(finding, "evidence", {})
        detail = describe_measurements(evidence)
        self.status.setText(
            " · ".join(filter(None, (detail, self.inspection.reasons[row]))) or _LABELS.get(finding.kind, finding.kind)
        )

    def _set_verdict(self, index):
        item = self.results.currentItem()
        if item is not None:
            original = item.data(Qt.ItemDataRole.UserRole + 1) or item.text()
            item.setData(Qt.ItemDataRole.UserRole + 1, original)
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setText(f"{self.verdict.itemText(index)} · {original}" if index else original)

    def _toggle_analog(self):
        row = self.results.currentRow()
        if self.inspection is None or row < 0:
            return
        if self.analog_button.text() == "Вернуться к находке":
            self._focus(row)
            return
        name, bounds = self.inspection.analogs[row]
        x1, y1, x2, y2 = bounds.bounds
        self._highlight([bounds], "#bd94ff")
        self.editor.fitInView(
            QRectF(x1, y1, x2 - x1, y2 - y1).adjusted(-4, -4, 4, 4), Qt.AspectRatioMode.KeepAspectRatio
        )
        self.status.setText(f"Сопоставимый экземпляр · {name}")
        self.analog_button.setText("Вернуться к находке")

    def _preview(self):
        row = self.results.currentRow()
        if row < 0 or self.inspection is None:
            return
        from contour.ui.topology_preview import compare

        finding = self.inspection.findings[row]
        self._highlight(
            [finding.patch],
            "#ff6262" if finding.kind in {"extra_metal", "narrow_bridge", "extra_via", "point_touch"} else "#61e7a1",
        )
        snapshot, limit = self.inspection, self.limit.value()
        if finding.kind == "shifted_via" and finding.polygon_ids:
            old = snapshot.index.objects[finding.layer, snapshot.frame, finding.polygon_ids[0]]
            pen = QPen(QColor("#ff6262"))
            pen.setCosmetic(True)
            self.previous_site = self.editor.scene().addPath(_shapely_polygon_parts_to_path(old.geometry), pen)
            self.previous_site.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.previous_site.setZValue(10001)
        self._run("preview", partial(compare, snapshot, finding, limit))

    def _trace_mode(self, enabled):
        if enabled:
            self.editor.set_tool(EditorTool.SELECT)
            self._selected(self.editor.scene().selected_polygon_id())
        else:
            self._stop()
            self.session = None
            self._display()

    def _selected(self, identifier):
        if not self.trace_mode.isChecked():
            return
        if self.inspection is None:
            if identifier is not None and (self.future is None or self.job_kind != "index"):
                self.scan(trace_only=True)
            return
        self.session = None
        self.traced_count = 0
        self._stop()
        self._clear_overlay()
        active = self.editor.scene()._polygons.get(identifier)
        if active is not None and not active.is_hole:
            layer = "via" if is_via_polygon(active) else "M1"
            key = (layer, self.inspection.frame, identifier)
            if key in self.inspection.index.objects:
                self.session = self.inspection.index.start(key)
                self._advance()

    def _advance(self):
        if self.session and self.future is None:
            session, limit = self.session, self.traced_count + self.limit.value()
            self._run("trace", lambda stop: session.advance(limit=limit, cancelled=stop.is_set))
