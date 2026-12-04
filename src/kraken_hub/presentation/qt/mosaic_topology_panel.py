"""Progressive layer review in the existing stitched-block viewer."""

from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from functools import partial
from queue import Empty, SimpleQueue
from threading import Event
from time import monotonic

from PyQt6.QtCore import QEvent, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def _open_source(exporter, metadata, plan, export_source, stop):
    from kraken_hub.infrastructure.topology_mosaic import MosaicTopology
    from kraken_manager.domain.stitch_plan import LayerStitchRevision

    source = MosaicTopology(
        exporter,
        cancelled=stop.is_set,
        plan=LayerStitchRevision.from_dict(plan) if plan is not None else None,
        export_source=export_source,
    )
    if any(source.header[key] != metadata[key] for key in ("job_id", "plan_sha256", "render")):
        source.close()
        raise ValueError("Экспорт векторов относится к другой версии мозаики")
    return source


def _scan(exporter, metadata, plan, export_source, updates, stop):
    from kraken_manager.infrastructure.stitching import StitchCancelled

    source = _open_source(exporter, metadata, plan, export_source, stop)
    last = 0.0
    done = 0
    pending = []
    try:
        for done, page in enumerate(source.scan(stop.is_set), 1):
            pending.extend(page.findings)
            if monotonic() - last >= 0.1:
                updates.put((done, source.rows * source.columns, pending))
                pending = []
                last = monotonic()
    except StitchCancelled, CancelledError:
        if not stop.is_set():
            source.close()
            raise
    except BaseException:
        source.close()
        raise
    updates.put((done, source.rows * source.columns, pending))
    return source


def _cells(existing, open_source, bounds, function, updates, stop):
    from kraken_hub.infrastructure.topology_mosaic_cells import scan_cells
    from kraken_manager.infrastructure.stitching import StitchCancelled

    source = existing or open_source(stop)
    try:
        for number, matches, sites in scan_cells(source, bounds, function, stop.is_set):
            updates.put((number, matches, sites, function))
    except StitchCancelled, CancelledError:
        if not stop.is_set():
            if existing is None:
                source.close()
            raise
    except BaseException:
        if existing is None:
            source.close()
        raise
    return source


def _advance(index, session, stop):
    result = session.advance(cancelled=stop.is_set)
    return index, session, result


def _trace(load_trace, column, row, xy, stop):
    index, session = load_trace(column, row, xy, stop.is_set)
    return _advance(index, session, stop)


def _preview_site(source, site, stop):
    if site.finding.kind == "seam_shift":
        return source.preview(site, stop.is_set), None
    from contour.application.topology_inspection import Inspection
    from contour.ui.topology_preview import compare

    index = source.tile_index(site.column, site.row, stop.is_set)
    comparison = compare(Inspection("", index, (), (), {}), site.finding, 1000, stop)
    if comparison is None:
        return "Сравнение остановлено", None
    message, bounds, before, after = comparison
    return message, (bounds, before, after)


def _trace_current_block(path, reader, metadata, column, row, xy, stop):
    from kraken_hub.infrastructure.topology_mosaic import trace_local_block, trace_registered_block

    if path is not None:
        load_trace = partial(trace_local_block, path, metadata)
    else:
        load_trace = partial(trace_registered_block, *reader, metadata)
    return _trace(load_trace, column, row, xy, stop)


class _SiteItem(QListWidgetItem):
    def __lt__(self, other):
        def rank(site):
            finding = site.finding
            return (not bool(site.conflicting_frames), -finding.score, finding.xy, finding.kind)

        return rank(self.data(Qt.ItemDataRole.UserRole)) < rank(other.data(Qt.ItemDataRole.UserRole))


class MosaicTopologyPanel(QWidget):
    def __init__(self, viewer, exporter, plan, export_source, vector_reader):
        super().__init__(viewer)
        self.viewer = viewer
        self.exporter = exporter
        self.plan, self.export_source = plan, export_source
        self.vector_reader = vector_reader
        self.source = self.future = self.session = None
        self.updates = SimpleQueue()
        self.stop = Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mosaic-review")
        self.disposed = False
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._receive)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        self.scan_button = QPushButton("Проверить топологию слоя")
        self.scan_button.clicked.connect(self.scan)
        actions.addWidget(self.scan_button)
        self.preview_button = QPushButton("Проверить гипотезу")
        self.preview_button.clicked.connect(self.preview)
        actions.addWidget(self.preview_button)
        self.originals = QPushButton("Исходные кадры")
        self.originals.clicked.connect(self._originals)
        actions.addWidget(self.originals)
        self.trace_mode = QCheckBox("Локальная цепь")
        self.trace_mode.setToolTip("Щёлкните по проводнику в блоке мозаики")
        actions.addWidget(self.trace_mode)
        self.resume = QPushButton("Продолжить обход")
        self.resume.clicked.connect(self._resume)
        actions.addWidget(self.resume)
        layout.addLayout(actions)
        from .mosaic_cell_controls import MosaicCellControls

        self.cells = MosaicCellControls(self)
        layout.addWidget(self.cells)
        self.results = QListWidget()
        self.results.setMaximumHeight(110)
        self.results.currentRowChanged.connect(self._selected)
        layout.addWidget(self.results)
        self.comparison = QLabel()
        self.comparison.hide()
        layout.addWidget(self.comparison)
        self.status = QLabel()
        self.status.setWordWrap(True)
        if viewer._path is None and vector_reader is None:
            self.status.setText(
                "Для локального обхода сначала проверьте слой"
                if exporter is not None
                else "Исходные векторы недоступны"
            )
        layout.addWidget(self.status)
        self.viewer.image.installEventFilter(self)
        viewer.destroyed.connect(self.shutdown)
        self._controls()

    def _controls(self):
        ready = self.source is not None and self.future is None
        self.preview_button.setEnabled(ready and self.results.currentRow() >= 0)
        self.originals.setEnabled(
            self.preview_button.isEnabled() and self.plan is not None and self.export_source is not None
        )
        self.trace_mode.setEnabled(
            self.future is None and (ready or self.vector_reader is not None or self.viewer._path is not None)
        )
        self.resume.setEnabled(self.future is None and self.session is not None)
        self.scan_button.setEnabled(self.future is not None or self.exporter is not None)
        self.scan_button.setText("Остановить" if self.future else "Проверить топологию слоя")
        self.cells.setEnabled(self.future is None and (ready or self.exporter is not None))

    def scan(self):
        if self.future:
            self.stop.set()
            return
        if self.source is not None:
            self.source.close()
            self.source = None
        self.session = None
        self.results.clear()
        self.cells.instances.clear()
        self.viewer.mark_site(None)
        self.status.setText("Подготовка проверенной версии векторов…")
        self._run(
            "scan", partial(_scan, self.exporter, self.viewer._metadata, self.plan, self.export_source, self.updates)
        )

    def _run(self, kind, work):
        self.stop = Event()
        self.kind = kind
        self.future = self.pool.submit(work, self.stop)
        self.timer.start()
        self._controls()

    def remove_cell_sites(self):
        for row in reversed(range(self.results.count())):
            if self.results.item(row).data(Qt.ItemDataRole.UserRole + 1):
                self.results.takeItem(row)

    def start_cells(self, bounds, function, updates):
        opener = partial(_open_source, self.exporter, self.viewer._metadata, self.plan, self.export_source)
        self._run("cells", partial(_cells, self.source, opener, bounds, function, updates))

    def _cell_updates(self):
        from contour.topology_labels import FINDING_LABELS

        sites = self.cells.drain()
        for site in sites:
            f = site.finding
            item = _SiteItem(
                f"{FINDING_LABELS.get(f.kind, f.kind)} · {self.cells.function.text()} · {f.xy[0]:.1f}, {f.xy[1]:.1f}"
            )
            item.setData(Qt.ItemDataRole.UserRole, site)
            item.setData(Qt.ItemDataRole.UserRole + 1, True)
            self.results.addItem(item)
        if sites:
            self.results.sortItems()

    def _drain(self):
        while True:
            try:
                done, total, findings = self.updates.get_nowait()
            except Empty:
                break
            if findings:
                from contour.topology_labels import FINDING_LABELS
            for site in findings:
                finding = site.finding
                x, y = finding.xy
                item = _SiteItem(
                    f"{FINDING_LABELS.get(finding.kind, finding.kind)} · ({x:.1f}, {y:.1f}) · {finding.score:.2f}"
                )
                item.setData(Qt.ItemDataRole.UserRole, site)
                self.results.addItem(item)
            if findings:
                self.results.sortItems()
            self.status.setText(f"Блоков проверено: {done}/{total} · находок: {self.results.count()}")

    def _receive(self):
        if self.kind == "scan":
            self._drain()
        elif self.kind == "cells":
            self._cell_updates()
        if not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        try:
            value = future.result()
            if self.kind == "scan":
                self._drain()
                self.source = value
                if value.notices:
                    self.status.setText(self.status.text() + "\n" + "\n".join(value.notices))
            elif self.kind == "cells":
                self._cell_updates()
                self.source = value
            elif self.kind == "preview" and not self.stop.is_set():
                self.status.setText(value[0])
                if value[1] is not None:
                    from contour.ui.topology_preview import comparison_pixmap

                    self.comparison.setPixmap(comparison_pixmap(*value[1]))
                    self.comparison.show()
            elif self.kind == "originals" and not self.stop.is_set():
                self._show_originals(value)
            elif self.kind == "trace" and not self.stop.is_set():
                index, session, result = value
                self.session = None if result.complete else (index, session)
                self.viewer.mark_site(None, tuple(index.objects[key].geometry for key in result.keys))
                status = "Обход завершён" if result.complete else "Достигнут лимит"
                self.status.setText(f"{status} в окне соседних блоков · объектов: {len(result.keys)}")
        except Exception as exc:
            self.status.setText(str(exc) or "Остановлено")
        if self.stop.is_set():
            self.status.setText(f"Остановлено · находок: {self.results.count()}")
        self._controls()

    def _selected(self, row):
        self.session = None
        self.comparison.hide()
        if self.future and self.kind != "scan":
            self.stop.set()
        self._controls()
        if row >= 0:
            from contour.topology_labels import describe_measurements

            site = self.results.item(row).data(Qt.ItemDataRole.UserRole)
            self.viewer.column.setValue(site.column)
            self.viewer.row.setValue(site.row)
            self.viewer.mark_site(site.finding.xy)
            self.viewer.refresh()
            detail = describe_measurements(site.finding.evidence)
            if site.finding.kind == "seam_shift":
                stats = site.finding.evidence
                if site.finding.layer == "conductor":
                    detail = f"Совпадающие участки независимых дорожек: {stats['sites']:.0f}. "
                else:
                    detail = f"Переходы совпадают по форме в {stats['sites']:.0f} точках у границы перекрытия. "
                measurement = "Поперечная составляющая смещения" if stats.get("transverse_only") else "Смещение"
                detail += (
                    f"{measurement} от кадра {site.conflicting_frames[0]} к {site.conflicting_frames[1]}: "
                    f"({stats['dx']:.2g}, {stats['dy']:.2g}) px"
                )
            elif site.conflicting_frames:
                detail += " · Расхождение совмещённых кадров: " + ", ".join(site.conflicting_frames)
            self.status.setText(detail)

    def preview(self):
        site = self.results.currentItem().data(Qt.ItemDataRole.UserRole)
        source = self.source
        self.viewer.mark_site(site.finding.xy, (site.finding.patch,))
        self._run("preview", partial(_preview_site, source, site))

    def _originals(self):
        from kraken_hub.infrastructure.topology_originals import original_patches

        site = self.results.currentItem().data(Qt.ItemDataRole.UserRole)
        self._run(
            "originals", lambda stop: original_patches(self.plan, self.export_source, site.finding.xy, stop.is_set)
        )

    def _show_originals(self, patches):
        if not patches:
            self.status.setText("В этой точке нет зарегистрированного исходного кадра")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Участок на исходных кадрах")
        layout = QVBoxLayout(dialog)
        choices = QComboBox()
        choices.addItems([label for label, _, _ in patches])
        layout.addWidget(choices)
        picture = QLabel()
        layout.addWidget(picture)

        def display(index):
            _, pixels, (x, y) = patches[index]
            h, w, _ = pixels.shape
            image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(image).scaled(w * 4, h * 4)
            painter = QPainter(pixmap)
            painter.setPen(QPen(QColor("#ffb000"), 2))
            painter.drawEllipse(round(x * 4) - 8, round(y * 4) - 8, 16, 16)
            painter.end()
            picture.setPixmap(pixmap)

        choices.currentIndexChanged.connect(display)
        display(0)
        dialog.exec()

    def eventFilter(self, obj, event):
        if (
            obj is self.viewer.image
            and event.type() == QEvent.Type.MouseButtonPress
            and (self.trace_mode.isChecked() and self.future is None and event.button() == Qt.MouseButton.LeftButton)
        ):
            xy = self.viewer.image_coordinate(event.position())
            if xy is not None:
                position, column, row = xy
                self.session = None
                if self.source is not None:
                    work = partial(_trace, self.source.trace_at, column, row, position)
                elif self.viewer._path is not None or self.vector_reader is not None:
                    work = partial(
                        _trace_current_block,
                        self.viewer._path,
                        self.vector_reader,
                        self.viewer._metadata,
                        column,
                        row,
                        position,
                    )
                else:
                    return False
                self._run("trace", work)
                return True
        return super().eventFilter(obj, event)

    def _resume(self):
        if self.session and self.future is None:
            self._run("trace", partial(_advance, *self.session))

    def shutdown(self):
        if self.disposed:
            return
        self.disposed = True
        self.stop.set()
        self.timer.stop()
        if self.future and self.kind in ("scan", "cells"):

            def cleanup(future):
                if not future.cancelled() and future.exception() is None:
                    future.result().close()
                elif self.source:
                    self.source.close()

            self.future.add_done_callback(cleanup)
        elif self.source:
            source = self.source
            if self.future:
                self.future.add_done_callback(lambda _: source.close())
            else:
                source.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
