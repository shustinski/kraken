"""Presenter applies an explicit startup dataset directory as dataset mode.

When a launch (managed ``frames.dataset.prepare.v1`` job or the CLI
``--dataset-dir``) names a dataset directory, the user intends to build a
dataset, so the dataset-mode toggle must be enabled. Otherwise, with streamed
(managed) CIFs there is no save target and vector edits fail to persist.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from unittest.mock import MagicMock

from PyQt6.QtWidgets import QApplication

from contour.application.model import ContourApplicationModel, StartupConfiguration
from contour.application.presenter import ContourPresenter
from contour.application.view import ContourMainView


def _app() -> QApplication:
    instance = QApplication.instance()
    return instance if instance is not None else QApplication([])


def test_startup_with_dataset_dir_checks_dataset_mode_checkbox(tmp_path) -> None:
    app = _app()
    model = ContourApplicationModel(
        startup=StartupConfiguration(dataset_dir=str(tmp_path / "dataset"))
    )
    view = ContourMainView()
    try:
        assert view.widget.dataset_mode_checkbox.isChecked() is False

        ContourPresenter(model=model, view=view).initialize()
        app.processEvents()

        assert view.widget.dataset_mode_checkbox.isChecked() is True
        assert view.widget.dataset_dir_edit.text() == str(tmp_path / "dataset")
    finally:
        view.close()
        view.deleteLater()
        app.processEvents()


def test_startup_without_dataset_dir_leaves_dataset_mode_unchanged(tmp_path) -> None:
    app = _app()
    model = ContourApplicationModel(
        startup=StartupConfiguration(output_dir=str(tmp_path / "output"))
    )
    view = ContourMainView()
    try:
        ContourPresenter(model=model, view=view).initialize()
        app.processEvents()

        assert view.widget.dataset_mode_checkbox.isChecked() is False
    finally:
        view.close()
        view.deleteLater()
        app.processEvents()


def test_enable_dataset_mode_checks_widget_checkbox() -> None:
    app = _app()
    view = ContourMainView()
    try:
        assert view.widget.dataset_mode_checkbox.isChecked() is False
        view.enable_dataset_mode()
        assert view.widget.dataset_mode_checkbox.isChecked() is True
    finally:
        view.close()
        view.deleteLater()
        app.processEvents()


def test_presenter_calls_enable_dataset_mode_when_dataset_dir_set() -> None:
    view = MagicMock()
    model = ContourApplicationModel(
        startup=StartupConfiguration(dataset_dir="C:/datasets/run")
    )

    ContourPresenter(model=model, view=view).initialize()

    view.set_dataset_directory.assert_called_once_with("C:/datasets/run")
    view.enable_dataset_mode.assert_called_once_with()


def test_presenter_does_not_enable_dataset_mode_without_dataset_dir() -> None:
    view = MagicMock()
    model = ContourApplicationModel(startup=StartupConfiguration())

    ContourPresenter(model=model, view=view).initialize()

    view.set_dataset_directory.assert_not_called()
    view.enable_dataset_mode.assert_not_called()
