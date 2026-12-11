"""Desktop result transfer leaves Qt responsive and refreshes its project."""

from threading import Event
from types import SimpleNamespace

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMainWindow, QProgressDialog

from kraken_hub.presentation.qt.parts.run_remote_interactive_job import RunRemoteInteractiveJobMixin


def test_upload_progress_keeps_qt_responsive_and_refreshes_result(qtbot, tmp_path):
    released = Event()
    calls = []

    def run(project_id, job_id, *, registry, progress):
        progress(1, 3, "Передача результатов на сервер")
        assert released.wait(5), "GUI did not release the background transfer"
        progress(3, 3, "Передача результатов на сервер")
        progress(0, 0, "Сохранение результатов в проекте")
        return {"imported": {"job": {"state": "succeeded"}}}

    class Host(RunRemoteInteractiveJobMixin):
        pass

    host = Host()
    host.shell = QMainWindow()
    qtbot.addWidget(host.shell)
    host.shell.show()
    host.service = SimpleNamespace(run_interactive_job=run)
    host._project_id = "project"
    host._workspace = SimpleNamespace(_selected_layer_id="layer")
    host._load_representations = lambda *args: calls.append("matrix")
    host._refresh_layer_pipeline = lambda *args, **kwargs: calls.append("pipeline")
    host.my_work_refresh = lambda: calls.append("work")
    host._error = lambda message: calls.append(message)
    ticks = []
    timer = QTimer(host.shell)
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(True))
    timer.start()
    host._run_remote_interactive_job(SimpleNamespace(project_id="project", layer_id="layer", id="job"), registry=None)
    try:
        dialog = host.shell.findChild(QProgressDialog)
        qtbot.waitUntil(lambda: dialog.isVisible() and dialog.value() == 1 and len(ticks) >= 3)
        assert dialog.maximum() == 3
        assert "1 из 3" in dialog.labelText()
        assert calls == []
        assert dialog.grab().save(str(tmp_path / "upload-progress.png"))
    finally:
        released.set()
        qtbot.waitUntil(lambda: not host._background_workers)
    assert calls == ["matrix", "pipeline", "work"]
    assert "сохранены" in host.shell.statusBar().currentMessage()
