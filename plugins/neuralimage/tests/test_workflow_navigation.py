from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from neuralimage.application.dto import MainWindowState, SettingsState
from neuralimage.application.services.validation import get_processing_start_issues
from neuralimage.lib.data_interfaces import WorkMode
from neuralimage.view.main_window import MainView
from neuralimage.view.settings_panel import SettingsPanel


@pytest.fixture
def window(monkeypatch, tmp_path):
    monkeypatch.setenv("NEURALIMAGE_SETTINGS_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    panel = SettingsPanel()
    view = MainView(panel)
    view.connect_internal_signals()
    view.show()
    app.processEvents()
    yield view, panel, app
    view.allow_close()
    view.deleteLater()
    app.processEvents()


def test_stages_use_same_settings_and_search_returns_to_selected_page(window):
    view, panel, app = window
    assert view.workflow_steps.count() == 6
    assert view._settings_content is panel._scroll_area
    view.show_workflow_stage("training")
    panel.epochs_spinbox.setValue(17)
    assert panel.settings_tabs.currentIndex() == panel._page_indexes["training"]
    assert view._stage_pages["training"].isAncestorOf(panel.epochs_spinbox)
    view.show_workflow_stage("run")
    assert view.btn_start.isVisible()
    assert view.progress_group.isVisible()
    assert view.queue_dock.isVisible()
    panel.show_settings_page("training")
    app.processEvents()
    assert view._current_stage == "training"
    assert panel.epochs_spinbox.value() == 17
    assert not view.settings_dock.isVisible()


@pytest.mark.parametrize("mode", [item.value for item in WorkMode])
def test_stage_applicability_and_checkpoint(window, mode):
    view, panel, app = window
    view.apply_work_mode(mode)
    training_only = mode in {WorkMode.train_only.value, WorkMode.continue_training.value}
    recognition_enabled = bool(view.workflow_steps.item(4).flags() & Qt.ItemFlag.ItemIsEnabled)
    assert recognition_enabled != training_only
    view.show_workflow_stage("paths")
    assert view.source_path_row.isVisible() != training_only
    view.show_workflow_stage("training")
    if mode == WorkMode.recognition_only.value:
        assert view.model_path.isVisible()
        assert view.checkpoint_hint.isVisible()
        assert not panel.epochs_spinbox.isVisible()


def test_run_reasons_links_and_language(window):
    view, panel, app = window
    view.set_start_blockers(["Missing <model>"])
    view.show_workflow_stage("run")
    assert "Missing &lt;model&gt;" in view.run_readiness.text()
    view.run_readiness.linkActivated.emit("paths")
    assert view._current_stage == "paths"
    view.apply_ui_language("en")
    assert view.workflow_steps.item(5).text().startswith("06  Run and execution")
    assert "Before starting" in view.run_readiness.text()


def test_missing_input_links_target_the_exact_field_and_stage(window):
    view, panel, app = window
    issues = get_processing_start_issues(MainWindowState(work_mode=WorkMode.recognition_only.value))
    view.set_start_issues([issue for issue in issues if issue.code == "model"], [])
    assert 'href="path:model_path"' in view.run_readiness.text()
    assert "(1)" in view.workflow_steps.item(3).text()
    view.run_readiness.linkActivated.emit("path:model_path")
    assert view._current_stage == "training"
    view.apply_ui_language("en")
    assert "Choose an existing model file." in view.run_readiness.text()
    view.apply_work_mode(WorkMode.recognition_only.value)
    assert not view.workflow_steps.item(2).flags() & Qt.ItemFlag.ItemIsEnabled
    view.show_workflow_stage("data")
    assert view._current_stage == "training"


def test_prediction_issue_opens_predictions_tab(window):
    view, panel, _app = window
    view.show_workflow_stage("run")
    view.set_start_issues([], [("target_boundary", "Incompatible architecture")])
    assert 'href="setting:sem:target_boundary"' in view.run_readiness.text()
    view.run_readiness.linkActivated.emit("setting:sem:target_boundary")
    assert view._current_stage == "training"
    assert panel.training_sections.currentWidget().isAncestorOf(panel.sem_segmentation_controls["target_boundary"])


def test_monitor_tabs_keep_live_metrics_and_log_widgets(window):
    view, panel, app = window
    view._metrics_toggle_action.trigger()
    assert view._current_stage == "run"
    assert view.monitor_tabs.currentIndex() == 1
    view.metrics_message.emit({"type": "train_epoch", "epoch": 1, "loss": 0.6})
    view._log_toggle_action.trigger()
    assert view.monitor_tabs.currentIndex() == 2
    view.log_message.emit("live stage test")
    assert view.log_layout.count() > 0


def test_run_preview_fits_1200_by_800_after_settings_navigation(window):
    view, panel, app = window
    view.show_workflow_stage("data")
    view.show_workflow_stage("training")
    view.show_workflow_stage("run")
    view.resize(1200, 800)
    view._set_preview_image(view.preview_image_label, np.full((512, 512), 128, dtype=np.uint8))
    app.processEvents()
    assert view.size().width() == 1200
    assert view.size().height() == 800
    preview_origin = view.preview_image_label.mapTo(view.centralWidget(), view.preview_image_label.rect().topLeft())
    assert preview_origin.y() + view.preview_image_label.height() <= view.centralWidget().height()
    assert not view.preview_image_label.pixmap().isNull()


@pytest.mark.parametrize("mode", [WorkMode.train_only.value, WorkMode.train_and_recognition.value])
def test_run_command_rejects_live_configuration_errors(tmp_path, mode):
    from neuralimage.presenter.task_flow import on_start_requested

    presenter = SimpleNamespace(
        _save_windows_to_qsettings=Mock(),
        _update_main_window_state=Mock(),
        _update_settings_window_state=Mock(),
        main_window_state=MainWindowState(
            work_mode=mode,
            epochs=5,
            sample_folder=str(tmp_path),
            label_folder=str(tmp_path),
            source_folder=str(tmp_path),
            result_folder=str(tmp_path),
        ),
        settings_state=SettingsState(),
        settings_panel=SimpleNamespace(_configuration_errors=[("context_dim", "Invalid dimensions")]),
        view=SimpleNamespace(show_warning=Mock()),
        message_bus=Mock(),
        _processing_session=Mock(),
    )
    on_start_requested(presenter)
    presenter._processing_session.enqueue_task.assert_not_called()
    presenter.view.show_warning.emit.assert_called_once_with("Invalid dimensions")
