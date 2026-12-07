"""test_hub_manager_app: test review return preview."""
from __future__ import annotations
from types import SimpleNamespace
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHeaderView,
    QMessageBox,
    QTableWidget,
    QWidget,
)
from kraken_hub.presentation.qt.manager_app import (
    DesktopController,
)

def test_review_return_preview_is_resizable(qapp, qtbot, monkeypatch) -> None:
    controller = object.__new__(DesktopController)
    controller.shell = QWidget()
    controller.session = SimpleNamespace(principal=object())
    report = SimpleNamespace(
        items=tuple(
            SimpleNamespace(
                relative_path=f"frames/frame-{index:03d}.cif",
                status=SimpleNamespace(value="unchanged"),
            )
            for index in range(50)
        ),
        can_commit=False,
    )

    class Service:
        def review_return_preflight(self, **_kwargs):
            return object(), SimpleNamespace(report=report)

    controller.service = Service()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: "review")
    inspected = []

    def inspect_preview(dialog: QDialog) -> QDialog.DialogCode:
        assert dialog.minimumWidth() == 560
        assert dialog.minimumHeight() == 320
        assert dialog.width() >= 760
        assert dialog.height() >= 500
        assert dialog.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint
        assert dialog.maximumWidth() > dialog.minimumWidth()
        assert dialog.maximumHeight() > dialog.minimumHeight()
        table = dialog.findChild(QTableWidget)
        assert table is not None
        assert table.rowCount() == 50
        assert (
            table.horizontalHeader().sectionResizeMode(0)
            is QHeaderView.ResizeMode.Stretch
        )
        inspected.append(True)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect_preview)

    controller.load_review_return()
    qtbot.waitUntil(lambda: bool(inspected))
    qtbot.waitUntil(lambda: not controller._background_workers)

def test_review_return_without_changed_files_refreshes_current_matrix(
    qapp, qtbot, monkeypatch
) -> None:
    controller = object.__new__(DesktopController)
    controller.shell = QWidget()
    controller.session = SimpleNamespace(principal=object())
    controller._project_id = "project-1"
    controller._workspace = SimpleNamespace(_selected_layer_id="layer-1")
    refreshed = []
    controller._load_representations = lambda *args: refreshed.append(args)
    report = SimpleNamespace(
        items=(
            SimpleNamespace(
                relative_path="frames/frame-001.cif",
                status=SimpleNamespace(value="unchanged"),
            ),
        ),
        can_commit=True,
    )

    class Service:
        def review_return_preflight(self, **_kwargs):
            return object(), SimpleNamespace(report=report)

        def commit_review_return(self, **_kwargs):
            return SimpleNamespace(candidate_versions=(), batch=SimpleNamespace(project_id="project-1", state=SimpleNamespace(value="awaiting_acceptance")))

        def project_permissions(self, *_args):
            from kraken_manager.domain.identity import Permission
            return {Permission.ACCEPT_REVIEW}

        def accept_review(self, **kwargs):
            assert kwargs["candidate_version_ids"] == ()
            accepted.append(True)

        def review_candidate_version_ids(self, _batch):
            return ()

    controller.service = Service()
    accepted = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: "review")
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)
    monkeypatch.setattr(QMessageBox, "exec", lambda _dialog: 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda dialog: next(button for button in dialog.buttons() if button.text() == "Принять"))
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)

    controller.load_review_return()

    qtbot.waitUntil(lambda: bool(refreshed))
    qtbot.waitUntil(lambda: not controller._background_workers)
    assert refreshed == [(controller._workspace, "project-1", "layer-1")]
    assert accepted == [True]


def test_corrector_return_waits_for_manager_without_acceptance_dialog(qapp, monkeypatch):
    controller = object.__new__(DesktopController)
    controller.shell = QWidget()
    controller.session = SimpleNamespace(principal=object())
    controller.service = SimpleNamespace(project_permissions=lambda *_args: set())
    refreshed = []
    controller._refresh_current_matrix = lambda: refreshed.append(True)
    notices = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: notices.append(args[-1]))
    monkeypatch.setattr(QMessageBox, "exec", lambda *_args: (_ for _ in ()).throw(AssertionError("manager dialog shown")))
    controller._review_return_committed(SimpleNamespace(
        batch=SimpleNamespace(project_id="project", state=SimpleNamespace(value="awaiting_acceptance")),
        candidate_versions=(),
    ))
    assert refreshed == [True]
    assert "руководителем" in notices[0]
