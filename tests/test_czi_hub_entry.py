from PyQt6.QtWidgets import QApplication

from kraken_manager.presentation.qt.shell import ProjectManagerShell


def test_czi_viewer_action_is_available_without_project() -> None:
    app = QApplication.instance() or QApplication([])
    shell = ProjectManagerShell()
    received = []
    shell.cziViewerRequested.connect(lambda: received.append(True))
    try:
        assert shell.czi_viewer_action.isEnabled()
        shell.czi_viewer_action.trigger()
        app.processEvents()
        assert received == [True]
    finally:
        shell.close()
