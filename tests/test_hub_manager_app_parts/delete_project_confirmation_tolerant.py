"""test_hub_manager_app: tolerant delete-project name confirmation."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import pytest
from PyQt6.QtWidgets import (
    QDialog,
    QInputDialog,
    QMessageBox,
)
from kraken_hub.presentation.qt.manager_app import (
    DesktopController,
)
from kraken_manager.presentation.qt import (
    ProjectListItem,
    ProjectManagerShell,
)


def _controller(tmp_path: Path, deleted: list, project):
    class Service:
        @staticmethod
        def get_project(_project_id):
            return project

        @staticmethod
        def project_workspace(_project_id):
            return None

        @staticmethod
        def delete_project(**kwargs):
            deleted.append(kwargs)

    controller = object.__new__(DesktopController)
    controller.shell = ProjectManagerShell()
    controller.service = Service()
    controller.session = SimpleNamespace(principal=SimpleNamespace(id="principal-1"))
    controller.thumbnail_store_uri = ""
    controller._project_id = None
    controller._workspace = None
    controller._layer_dialog = None
    controller._project_workspaces = {}
    controller.refresh_projects = lambda: None
    controller._error = pytest.fail
    return controller


def test_delete_project_confirmation_accepts_invisible_name_variant(qapp, monkeypatch, tmp_path: Path) -> None:
    project = SimpleNamespace(id="project-1", name="Atmega")
    deleted: list = []
    controller = _controller(tmp_path, deleted, project)

    def confirm(dialog: QInputDialog):
        dialog.setTextValue("\u200bAtmega\u00a0")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QInputDialog, "exec", confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: pytest.fail("unexpected warning"))
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)

    controller.delete_project(ProjectListItem(project.id, project.name, 2, 2, "Local"))

    assert deleted == [
        {
            "principal": controller.session.principal,
            "project": project,
            "confirmation_name": "Atmega",
        }
    ]


def test_delete_project_confirmation_blocks_wrong_name_and_shows_expected(qapp, monkeypatch, tmp_path: Path) -> None:
    project = SimpleNamespace(id="project-1", name="Atmega")
    deleted: list = []
    warnings: list = []
    controller = _controller(tmp_path, deleted, project)

    def confirm(dialog: QInputDialog):
        dialog.setTextValue("Atmem")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QInputDialog, "exec", confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: warnings.append(_args[-1]))
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: pytest.fail("unexpected information"))

    controller.delete_project(ProjectListItem(project.id, project.name, 2, 2, "Local"))

    assert deleted == []
    assert any("Atmega" in text for text in warnings)
