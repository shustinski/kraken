"""test_hub_manager_app: archive-layer reason prompt."""
from __future__ import annotations
from types import SimpleNamespace
import pytest
from PyQt6.QtWidgets import QInputDialog
from kraken_hub.presentation.qt.manager_app import (
    DesktopController,
)
from kraken_manager.presentation.qt import (
    ProjectManagerShell,
)


def _controller(archived: list, project, layer):
    class Service:
        @staticmethod
        def get_project(_project_id):
            return project

        @staticmethod
        def get_layer(_project_id, _layer_id):
            return layer

        @staticmethod
        def archive_layer(**kwargs):
            archived.append(kwargs)

    controller = object.__new__(DesktopController)
    controller.shell = ProjectManagerShell()
    controller.service = Service()
    controller.session = SimpleNamespace(principal=SimpleNamespace(id="principal-1"))
    controller._workspace = object()
    controller._project_id = "project-1"
    controller._error = pytest.fail
    controller._load_layers = lambda *_args: None
    return controller


def test_archive_layer_prompts_reason_and_passes_it(qapp, monkeypatch) -> None:
    project = SimpleNamespace(id="project-1", name="Proj")
    layer = SimpleNamespace(id="layer-1", name="Metal 1")
    archived: list = []
    controller = _controller(archived, project, layer)
    prompts: list = []

    def ask(_parent, title, label, text=""):
        prompts.append((title, label))
        return "переработка разметки", True

    monkeypatch.setattr(QInputDialog, "getText", ask)

    controller._layer_manager_layer_action("layer-1", "archive_layer")

    assert prompts
    assert archived
    assert archived[0]["reason"] == "переработка разметки"
    assert archived[0]["layer"] is layer


def test_archive_layer_accepts_empty_reason(qapp, monkeypatch) -> None:
    project = SimpleNamespace(id="project-1", name="Proj")
    layer = SimpleNamespace(id="layer-1", name="Metal 1")
    archived: list = []
    controller = _controller(archived, project, layer)

    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("", True))

    controller._layer_manager_layer_action("layer-1", "archive_layer")

    assert archived
    assert archived[0]["reason"] == ""


def test_archive_layer_cancel_skips_service(qapp, monkeypatch) -> None:
    project = SimpleNamespace(id="project-1", name="Proj")
    layer = SimpleNamespace(id="layer-1", name="Metal 1")
    archived: list = []
    controller = _controller(archived, project, layer)

    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("что угодно", False))

    controller._layer_manager_layer_action("layer-1", "archive_layer")

    assert archived == []
