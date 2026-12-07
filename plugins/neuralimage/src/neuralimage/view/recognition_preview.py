"""Display a single-frame recognition using the desktop execution backend."""

from __future__ import annotations

import copy
import os
import shutil
from concurrent.futures import CancelledError, Future
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageQt
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QComboBox, QDialog, QLabel, QPushButton, QVBoxLayout, QWidget

from neuralimage.application.dto import MainWindowState, SettingsState
from neuralimage.application.services import build_workflow_parameters
from neuralimage.infrastructure.local_preview_session import LocalPreviewSession
from neuralimage.lib.data_interfaces import WorkMode
from neuralimage.lib.message_bus import MessageBus
from neuralimage.lib.ui_texts import get_ui_language
from neuralimage.view.main_window_parts.responsive_preview_label import ResponsivePreviewLabel


def _text(ru: str, en: str) -> str:
    return ru if get_ui_language() == "ru" else en


class _LocalPreview(QThread):
    def __init__(self, future: Future, session: LocalPreviewSession, bus: MessageBus):
        super().__init__()
        self.future, self.session, self.bus = future, session, bus

    def run(self) -> None:
        try:
            error = self.future.exception()
        except CancelledError as cancelled:
            error = cancelled
        if self.isInterruptionRequested():
            return
        if error is not None:
            self.bus.publish("error", str(error) or type(error).__name__)
        else:
            self.bus.publish("metrics", self.future.result())

    def stop(self) -> None:
        self.requestInterruption()
        self.session.close()


class RecognitionPreviewDialog(QDialog):
    preview_ready = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, frame: Path, model: Path, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(_text("Проверка на одном кадре", "Single-frame preview"))
        self.resize(760, 580)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"{frame.name}   ·   {model.name}"))
        self.mode = QComboBox()
        self.mode.addItems([_text("Исходник", "Source"), _text("Результат", "Output"), _text("Наложение", "Overlay")])
        self.mode.setEnabled(False)
        layout.addWidget(self.mode)
        self.image = ResponsivePreviewLabel()
        layout.addWidget(self.image, 1)
        self.status = QLabel(_text("Выполняется распознавание…", "Running recognition…"))
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.close_button = QPushButton(_text("Отменить", "Cancel"))
        self.close_button.clicked.connect(self.reject)
        layout.addWidget(self.close_button)
        self.source = self.output = None
        self.worker = None
        self.cancelled = False
        self.error = ""
        self.preview_ready.connect(self._set_images)
        self.failed.connect(self._error)
        self.mode.currentIndexChanged.connect(self._display)

    def mark_stale(self) -> None:
        if self.output is not None and not self.error:
            self.status.setText(_text("Показан результат предыдущих настроек", "Showing the previous settings"))

    def _metrics(self, payload: dict) -> None:
        if payload.get("type") == "recognition_preview":
            self.preview_ready.emit(payload.get("image"), payload.get("outputs"))

    def _set_images(self, source, output) -> None:
        if source is None or output is None:
            return
        self.source = Image.fromarray(source).convert("RGB")
        self.output = Image.fromarray(output).convert("L")
        self.mode.setEnabled(True)
        self.mode.setCurrentIndex(2)
        self._display()

    def _display(self) -> None:
        if self.source is None or self.output is None:
            return
        index = self.mode.currentIndex()
        if index == 2:
            mask = self.output.resize(self.source.size, Image.Resampling.NEAREST)
            tinted = Image.blend(self.source, Image.new("RGB", self.source.size, "#00bba9"), 0.55)
            image = Image.composite(tinted, self.source, mask)
        else:
            image = self.source if index == 0 else self.output
        self.image.set_source_pixmap(QPixmap.fromImage(ImageQt.ImageQt(image).copy()))

    def _error(self, message: str) -> None:
        self.error = message
        self.status.setText(message)

    def _finished(self) -> None:
        if self.cancelled:
            super().reject()
            return
        if not self.error:
            self.status.setText(
                _text("Результат для выбранных параметров", "Result for the selected settings")
                if self.output is not None
                else _text("Результат не получен", "No result was produced")
            )
        self.close_button.setText(_text("Закрыть", "Close"))
        self.accept()

    def reject(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.cancelled = True
            self.worker.stop()
            self.status.setText(_text("Отмена расчёта…", "Cancelling…"))
            return
        super().reject()

    def run_frame(self, frame: Path, model: Path, settings: SettingsState, url: str | None,
                  session: LocalPreviewSession | None = None) -> bool:
        settings = copy.deepcopy(settings)
        # Preview exports must stay inside the disposable output directory.
        if "active_learning" in settings.sem_segmentation_config:
            settings.sem_segmentation_config["active_learning"] = {"enabled": False}
        settings.sem_segmentation_config.pop("hard_mining", None)
        with TemporaryDirectory(prefix="neuralimage-preview-") as directory:
            root = Path(directory)
            main = MainWindowState(
                work_mode=WorkMode.recognition_only.value,
                source_folder=str(frame.parent),
                result_folder=str(root / "results"),
                model_path=str(model),
            )
            bus = MessageBus()
            bus.subscribe("metrics", self._metrics)
            bus.subscribe("error", self.failed.emit)
            if url:
                from neuralimage.remote.qt_worker import RemoteJobThread

                inputs = root / "frame"
                inputs.mkdir()
                try:
                    os.link(frame, inputs / frame.name)
                except OSError:
                    shutil.copyfile(frame, inputs / frame.name)
                self.worker = RemoteJobThread(
                    url=url,
                    main_state=replace(main, source_folder=str(inputs)),
                    settings_state=settings,
                    message_bus=bus,
                )
            else:
                local_session = session if session is not None else LocalPreviewSession()
                _, _, parameters = build_workflow_parameters(main, settings)
                parameters.source_files = [frame]
                self.worker = _LocalPreview(local_session.submit(parameters), local_session, bus)
            self.worker.finished.connect(self._finished)
            self.worker.start()
            try:
                return self.exec() == QDialog.DialogCode.Accepted
            finally:
                if self.worker.isRunning():
                    self.worker.stop()
                    self.worker.wait()
                self.worker = None
                if not url and (session is None or self.error):
                    local_session.close()
