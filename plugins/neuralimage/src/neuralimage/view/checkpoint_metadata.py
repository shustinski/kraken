"""Coalesce checkpoint inspection requests and discard outdated worker results."""

from __future__ import annotations

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, QTimer, pyqtSignal

from neuralimage.infrastructure.checkpoint_metadata import CheckpointMetadata, read_checkpoint_metadata


class _ResultSignals(QObject):
    finished = pyqtSignal(int, str, object)


class _MetadataWorker(QRunnable):
    def __init__(self, serial: int, filename: str) -> None:
        super().__init__()
        self.serial = serial
        self.filename = filename
        self.signals = _ResultSignals()

    def run(self) -> None:
        result = read_checkpoint_metadata(self.filename)
        self.signals.finished.emit(self.serial, self.filename, result)


class CheckpointMetadataReader(QObject):
    changed = pyqtSignal(str, object)

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._serial = 0
        self._filename = ""
        self._pending: tuple[int, str] | None = None
        self._worker: _MetadataWorker | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._dispatch)

    def request(self, filename: str, *, refresh: bool = False) -> None:
        filename = filename.strip()
        if filename == self._filename and not refresh:
            return
        self._serial += 1
        self._filename = filename
        self._pending = (self._serial, filename) if filename else None
        self.changed.emit(filename, None if filename else CheckpointMetadata(status="empty"))
        if self._pending:
            self._timer.start()

    def _dispatch(self) -> None:
        if self._worker is not None or self._pending is None:
            return
        serial, filename = self._pending
        self._pending = None
        self._worker = _MetadataWorker(serial, filename)
        self._worker.signals.finished.connect(self._finished)
        QThreadPool.globalInstance().start(self._worker)

    def _finished(self, serial: int, filename: str, result: CheckpointMetadata) -> None:
        self._worker = None
        if serial == self._serial and filename == self._filename:
            self.changed.emit(filename, result)
        if self._pending is not None:
            self._timer.start(0)
