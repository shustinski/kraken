"""Create frame projects and explicitly start layer stitching."""

from __future__ import annotations

import logging
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path

from kraken_core.theme import add_theme_menu
from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cartograph.application.pipeline import VerticalSliceRequest, load_registration_grid
from cartograph.application.quartets import register_quartets
from cartograph.domain.coordinates import GridCoordinate
from cartograph.infrastructure.render import BlendMode
from cartograph.presentation.qt.quartets import QuartetResults

from .project_matrix import FrameSource, ProjectMatrix, save_project


class _ProjectThread(QThread):
    def __init__(self, request, save_to, parent):
        super().__init__(parent)
        self.request = request
        self.save_to = save_to
        self.error = None

    def run(self):
        try:
            self.grid = load_registration_grid(self.request)
            self.source = FrameSource(self.grid)
            if self.save_to is not None and not self.isInterruptionRequested():
                save_project(self.save_to, self.grid)
        except Exception as exc:
            logging.getLogger(__name__).exception("Cannot open Cartograph project")
            self.error = str(exc) or type(exc).__name__


class _RegistrationThread(QThread):
    progress = pyqtSignal(str, int, int)
    quartet = pyqtSignal(object)
    layoutReady = pyqtSignal(object, object, object)

    def __init__(self, request, grid, destination, parent):
        super().__init__(parent)
        self.request, self.grid, self.destination = request, grid, destination
        self.error = None
        self.output = None

    def report(self, message, completed, total):
        if self.isInterruptionRequested():
            raise CancelledError("Регистрация остановлена")
        self.progress.emit(message, completed, total)

    def run(self):
        try:
            self.output = register_quartets(
                self.request,
                self.destination,
                grid=self.grid,
                progress=self.report,
                on_block=self.quartet.emit,
                on_layout=self.layoutReady.emit,
            )
        except CancelledError as exc:
            self.error = str(exc)
        except Exception as exc:
            logging.getLogger(__name__).exception("Cartograph registration failed")
            self.error = str(exc) or type(exc).__name__


class CartographWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Cartograph")
        self._worker = None
        self._matrix = None
        self._matrix_window = None
        self._project = None
        self._grid = None
        self._closing = False
        menu = self.menuBar().addMenu("Проект")
        self._open_action = menu.addAction("Открыть проект…", self._open_project)
        self._stitch_action = menu.addAction("Сшить слой", self._stitch_layer)
        self._stitch_action.setEnabled(False)
        self._detach_action = menu.addAction("Отсоединить матрицу кадров", self._toggle_matrix_window)
        self._detach_action.setEnabled(False)
        add_theme_menu(self)

        root = QWidget(self)
        outer = QVBoxLayout(root)
        self.tabs = QTabWidget()
        self.tabs.tabBarDoubleClicked.connect(self._matrix_tab_double_clicked)
        outer.addWidget(self.tabs, 1)
        setup = QWidget()
        self.tabs.addTab(setup, "Параметры слоя")
        layout = QVBoxLayout(setup)

        form = QFormLayout()
        self._path = QLineEdit()
        browse = QPushButton("Обзор…")
        browse.clicked.connect(self._browse)
        path_row = QHBoxLayout()
        path_row.addWidget(self._path)
        path_row.addWidget(browse)
        path_widget = QWidget()
        path_widget.setLayout(path_row)
        form.addRow("Папка кадров или grid.json", path_widget)
        self._frames_per_row = QSpinBox()
        self._frames_per_row.setRange(0, 2_147_483_647)
        self._frames_per_row.setSpecialValueText("Авто")
        self._frames_per_row.setToolTip(
            "Для папки без grid.json: кадры по имени слева направо, затем следующая строка."
        )
        form.addRow("Кадров в строке", self._frames_per_row)

        self._overlap_x = QSpinBox()
        self._overlap_y = QSpinBox()
        for axis, field in (("X", self._overlap_x), ("Y", self._overlap_y)):
            field.setRange(-1, 2_147_483_647)
            field.setSpecialValueText("Авто")
            field.setValue(150)
            field.setToolTip("Авто: перекрытие из grid.json или 10 % размера кадра по этой оси.")
            form.addRow(f"Перекрытие {axis}, пикс.", field)

        self._settings = QWidget()
        self._settings.setLayout(form)
        layout.addWidget(self._settings)
        self._create_button = QPushButton("Создать проект")
        self._create_button.clicked.connect(self._create_project)
        layout.addWidget(self._create_button)
        self._stop_button = QPushButton("Остановить расчёт")
        self._stop_button.clicked.connect(self._stop_batch)
        self._stop_button.hide()
        self._results: QuartetResults | None = None
        self._progress = QProgressBar()
        self._progress.hide()
        footer = QHBoxLayout()
        footer.addWidget(self._progress, 1)
        footer.addWidget(self._stop_button)
        outer.addLayout(footer)

        self._status = QLabel("Выберите папку. Для последовательных кадров укажите количество кадров в строке.")
        outer.addWidget(self._status)
        layout.addStretch()
        self.setCentralWidget(root)
        self.resize(960, 800)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select SEM tile folder")
        if folder:
            self._path.setText(folder)

    def _create_project(self):
        if not self._path.text().strip():
            QMessageBox.warning(self, "Cartograph", "Выберите папку кадров или grid.json.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Создать проект Cartograph", "layer.cartograph.json", "Проект Cartograph (*.json)"
        )
        if filename:
            self._load_project(Path(self._path.text().strip()), Path(filename))

    def _open_project(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Открыть проект Cartograph", "", "Проект Cartograph (*.json)")
        if filename:
            self._load_project(Path(filename), None)

    def _can_start(self):
        if self._worker is not None:
            return False
        if self._results is not None and self._results.finishing_exports():
            self._status.setText("Сохранение исправленных мозаик и таблиц…")
            return False
        return True

    def _load_project(self, path, save_to):
        if not self._can_start():
            return
        input_manifest = path / "grid.json" if path.is_dir() else path
        if save_to is not None and (save_to.suffix.lower() != ".json" or save_to.resolve() == input_manifest.resolve()):
            QMessageBox.warning(self, "Cartograph", "Выберите отдельный файл проекта с расширением .json.")
            return
        request = VerticalSliceRequest(path=path, center=GridCoordinate(1, 1), blend=BlendMode.ALPHA)
        if save_to is not None:
            request = replace(
                request,
                frames_per_row=self._frames_per_row.value() or None,
                overlap_x_px=self._overlap_x.value() if self._overlap_x.value() >= 0 else None,
                overlap_y_px=self._overlap_y.value() if self._overlap_y.value() >= 0 else None,
            )
        self._status.setText("Загрузка матрицы кадров…")
        self._launch(_ProjectThread(request, save_to, self))

    def _remove_results(self):
        if self._results is not None:
            self._results.map.close()
            self.tabs.removeTab(self.tabs.indexOf(self._results))
            self._results.deleteLater()
            self._results = None

    def _stitch_layer(self):
        if self._project is None or not self._can_start():
            return
        self._remove_results()
        self._results = QuartetResults(self)
        self.tabs.addTab(self._results, "Проверка сшивки")
        self._open_results()
        worker = _RegistrationThread(self._project, self._grid, self._project.path.parent, self)
        worker.progress.connect(self._set_progress)
        worker.quartet.connect(self._results.append)
        worker.layoutReady.connect(self._results.prepare)
        self._stop_button.setEnabled(True)
        self._stop_button.show()
        self._launch(worker)

    def _launch(self, worker):
        self._worker = worker
        self._settings.setEnabled(False)
        self._create_button.setEnabled(False)
        self._open_action.setEnabled(False)
        self._stitch_action.setEnabled(False)
        self._progress.setRange(0, 0)
        self._progress.show()
        worker.finished.connect(self._finished)
        worker.start()

    def _open_results(self) -> None:
        if self._results is not None:
            self.tabs.setCurrentWidget(self._results)

    def _stop_batch(self) -> None:
        if self._worker is not None:
            self._worker.requestInterruption()
            self._stop_button.setEnabled(False)
            self._status.setText("Остановка после текущей операции…")

    def _set_progress(self, message: str, completed: int, total: int) -> None:
        if not self._closing:
            self._status.setText(message)
            if isinstance(self._worker, _RegistrationThread) and self._results is not None:
                self._results.status.setText(message)
            self._progress.setRange(0, total)
            self._progress.setValue(completed)

    def _matrix_tab_double_clicked(self, index):
        if self._matrix is not None and self.tabs.widget(index) is self._matrix:
            self._toggle_matrix_window()

    def _toggle_matrix_window(self):
        if self._matrix_window is not None:
            self._matrix_window.close()
            return
        if self._matrix is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Матрица кадров · {self._project.path.name}")
        dialog.resize(self._matrix.size())
        layout = QVBoxLayout(dialog)
        self.tabs.removeTab(self.tabs.indexOf(self._matrix))
        layout.addWidget(self._matrix, 1)
        button = QPushButton("Вернуть во вкладку")
        button.clicked.connect(dialog.close)
        layout.addWidget(button)
        self._matrix_window = dialog
        dialog.finished.connect(self._dock_matrix)
        self._detach_action.setText("Вернуть матрицу кадров во вкладку")
        dialog.show()
        self._matrix.show()

    def _dock_matrix(self):
        dialog = self._matrix_window
        self._matrix_window = None
        self.tabs.insertTab(1, self._matrix, "Матрица кадров")
        self.tabs.setCurrentWidget(self._matrix)
        self._detach_action.setText("Отсоединить матрицу кадров")
        dialog.deleteLater()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None:
            self._closing = True
            self._worker.requestInterruption()
            self._status.setText("Остановка регистрации после текущей операции…")
            event.ignore()
            return
        if self._results is not None and self._results.finishing_exports():
            self._status.setText("Сохранение исправленных мозаик и таблиц…")
            self._closing = True
            QTimer.singleShot(250, self.close)
            event.ignore()
            return
        if self._matrix_window is not None:
            self._matrix_window.close()
        super().closeEvent(event)

    def _finished(self) -> None:
        worker = self._worker
        assert worker is not None
        self._worker = None
        worker.deleteLater()
        self._progress.hide()
        self._create_button.setEnabled(True)
        self._open_action.setEnabled(True)
        self._settings.setEnabled(True)
        self._stop_button.hide()
        if isinstance(worker, _RegistrationThread):
            self._results.batch_finished()
        self._stitch_action.setEnabled(self._project is not None)
        if self._closing:
            self._closing = False
            self.close()
            return
        if worker.error:
            self._status.setText(worker.error)
            if isinstance(worker, _RegistrationThread):
                self._results.status.setText(worker.error)
            if worker.error != "Регистрация остановлена":
                QMessageBox.critical(self, "Cartograph", worker.error)
            return
        if isinstance(worker, _ProjectThread):
            self._remove_results()
            if self._matrix_window is not None:
                self._matrix_window.close()
            if self._matrix is not None:
                self.tabs.removeTab(self.tabs.indexOf(self._matrix))
                self._matrix.deleteLater()
            self._project = replace(worker.request, path=worker.save_to or worker.request.path)
            self._grid = worker.grid
            self._matrix = ProjectMatrix(worker.grid, worker.source, self)
            self.tabs.addTab(self._matrix, "Матрица кадров")
            self.tabs.setCurrentWidget(self._matrix)
            self._matrix.zoom_to_fit()
            self._detach_action.setEnabled(True)
            self.setWindowTitle(f"Cartograph · {self._project.path.name}")
            self._status.setText(
                f"Кадров: {len(worker.grid.tiles)} · {worker.grid.col_count} × {worker.grid.row_count}"
            )
            self._stitch_action.setEnabled(True)
        else:
            self._status.setText(f"Обработано четвёрок: {len(self._results.model.blocks)} · {worker.output}")
            self._results.status.setText(self._status.text())
