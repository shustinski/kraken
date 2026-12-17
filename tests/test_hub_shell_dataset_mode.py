"""Режим отображения «Выборка» в меню матрицы Hub: меню, сигнал, persist и проброс в ядро."""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from kraken_core import settings as settings_module  # noqa: E402
from kraken_core.settings import QSettings  # noqa: E402
from kraken_core.frame_matrix.qt import FrameMatrixView  # noqa: E402
from kraken_hub.presentation.qt.parts.load_representations import LoadRepresentationsMixin  # noqa: E402
from kraken_manager.presentation.qt import ProjectManagerShell  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def isolated_settings(tmp_path):
    """Keep the product QSettings out of the developer's real Hub ini."""
    previous = settings_module._directory
    settings_module.configure_settings_directory(tmp_path / "settings")
    yield
    settings_module._directory = previous


def test_shell_menu_offers_dataset_for_both_channels(qapp, isolated_settings) -> None:
    shell = ProjectManagerShell()

    border = shell._visual_actions[("border", "dataset")]
    fill = shell._visual_actions[("fill", "dataset")]
    assert border.text() == "Выборка"
    assert fill.text() == "Выборка"
    assert border.isCheckable()
    assert fill.isCheckable()


def test_selecting_dataset_emits_signal_and_persists(qapp, isolated_settings) -> None:
    shell = ProjectManagerShell()
    emitted: list[tuple[str, str]] = []
    shell.cellVisualModeChanged.connect(lambda channel, mode: emitted.append((channel, mode)))

    shell._visual_actions[("border", "dataset")].trigger()
    shell._visual_actions[("fill", "dataset")].trigger()
    shell._ui_settings.sync()

    assert ("border", "dataset") in emitted
    assert ("fill", "dataset") in emitted
    settings = QSettings("Kraken", "KrakenHub")
    assert settings.value("matrix/border-mode") == "dataset"
    assert settings.value("matrix/fill-mode") == "dataset"


def test_dataset_mode_round_trips_through_visual_modes(qapp, isolated_settings) -> None:
    first = ProjectManagerShell()
    first._visual_actions[("border", "dataset")].trigger()
    first._visual_actions[("fill", "dataset")].trigger()
    first._ui_settings.sync()
    assert first.visual_modes() == ("dataset", "dataset")

    # A fresh shell reads the persisted selection back unchanged.
    second = ProjectManagerShell()
    assert second.visual_modes() == ("dataset", "dataset")


def test_hub_wiring_routes_dataset_mode_to_core_matrix(qapp, isolated_settings) -> None:
    # Reuse the real Hub handler and the real shell menu; prove the «dataset» value
    # reaches the core matrix widget without being dropped on the way.
    shell = ProjectManagerShell()
    matrix_view = FrameMatrixView(2, 1)
    controller = object.__new__(LoadRepresentationsMixin)
    controller.shell = shell
    controller._workspace = SimpleNamespace(matrix_view=matrix_view)
    shell.cellVisualModeChanged.connect(controller._set_matrix_visual_mode)

    shell._visual_actions[("border", "dataset")].trigger()
    shell._visual_actions[("fill", "dataset")].trigger()

    assert matrix_view.visual_modes() == ("dataset", "dataset")
    matrix_view.close()
