"""test_hub_manager_app: tolerant delete-layer name confirmation."""
from __future__ import annotations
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
    ProjectManagerShell,
)


def _controller(deleted: list, project, layer):
    class Service:
        @staticmethod
        def get_project(_project_id):
            return project

        @staticmethod
        def get_layer(_project_id, _layer_id):
            return layer

        @staticmethod
        def delete_layer(**kwargs):
            deleted.append(kwargs)

    controller = object.__new__(DesktopController)
    controller.shell = ProjectManagerShell()
    controller.service = Service()
    controller.session = SimpleNamespace(principal=SimpleNamespace(id="principal-1"))
    controller._workspace = object()
    controller._project_id = "project-1"
    controller._error = pytest.fail
    controller._load_layers = lambda *_args: None
    return controller


def test_layer_delete_confirmation_accepts_invisible_name_variant(qapp, monkeypatch) -> None:
    project = SimpleNamespace(id="project-1", name="Proj")
    layer = SimpleNamespace(id="layer-1", name="Metal 1")
    deleted: list = []
    controller = _controller(deleted, project, layer)

    def confirm(dialog: QInputDialog):
        dialog.setTextValue("METAL\u00a01")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QInputDialog, "exec", confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: pytest.fail("unexpected warning"))
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)

    controller._layer_manager_layer_action("layer-1", "delete_layer")

    assert deleted
    assert deleted[0]["confirmation_name"] == "Metal 1"
    assert deleted[0]["layer"] is layer


def test_layer_delete_confirmation_blocks_wrong_name_and_shows_expected(qapp, monkeypatch) -> None:
    project = SimpleNamespace(id="project-1", name="Proj")
    layer = SimpleNamespace(id="layer-1", name="Metal 1")
    deleted: list = []
    warnings: list = []
    controller = _controller(deleted, project, layer)

    def confirm(dialog: QInputDialog):
        dialog.setTextValue("Metal")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QInputDialog, "exec", confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: warnings.append(_args[-1]))
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: pytest.fail("unexpected information"))

    controller._layer_manager_layer_action("layer-1", "delete_layer")

    assert deleted == []
    assert any("Metal 1" in text for text in warnings)
