"""Catalog selection, prediction compatibility and effective run configuration."""

from __future__ import annotations

from copy import deepcopy
import subprocess
import sys
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication

from neuralimage.application.dto import MainWindowState, SettingsState
from neuralimage.application.services.workflow_mapper import build_workflow_parameters
from neuralimage.configuration import build_sem_segmentation_config
from neuralimage.model.NeuralNetwork.registrator import get_registered_model_names_by_type
from neuralimage.view.settings_panel import SettingsPanel


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(qapp):
    widget = SettingsPanel()
    widget.model_type_init(get_registered_model_names_by_type())
    widget.sync_business_logic_controls("train_only")
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_visible_catalog_keeps_restored_legacy_selection_under_filter(panel):
    panel.set_model("M 720k")
    panel.architecture_selector.category.setCurrentIndex(panel.architecture_selector.category.findData("stable"))
    assert panel.architecture_selector.model.currentData() == "M 720k"
    assert panel.get_selected_model() == "M 720k"
    assert panel.model_variants_groupbox.isHidden()
    assert panel._field_rows[panel.nn_model_type].isHidden()
    panel.model_type_init(get_registered_model_names_by_type())
    assert panel.get_selected_model() == "M 720k"
    panel.architecture_selector.model.setCurrentIndex(panel.architecture_selector.model.findData("EfficientUNet"))
    assert panel.get_selected_model() == "EfficientUNet"


def test_prediction_compatibility_is_visible_and_blocks_runtime(panel):
    panel.set_model("EfficientUNet")
    panel.sem_segmentation_controls["target_boundary"].setChecked(True)
    panel._validate_configuration_live()
    assert panel._configuration_errors
    assert len(panel.sem_segmentation_error_labels["target_boundary"].text()) > 1
    state = SettingsState(model="EfficientUNet", sem_segmentation_config=panel.get_sem_segmentation_config())
    with pytest.raises(ValueError, match="does not support auxiliary predictions"):
        build_workflow_parameters(MainWindowState(work_mode="train_only"), state)
    panel.set_model("FrameUnet")
    assert not panel._configuration_errors
    assert not panel.sem_segmentation_section_groupboxes["context"].isHidden()
    assert panel.training_sections.count() == 3


def test_inactive_context_is_retained_in_snapshot_but_does_not_block(panel):
    panel.set_model("EfficientUNet")
    controls = panel.sem_segmentation_controls
    controls["context_enabled"].setChecked(True)
    controls["context_dim"].setValue(127)
    controls["context_heads"].setValue(4)
    snapshot = panel.get_sem_segmentation_config()
    assert snapshot["context"]["attention_dim"] == 127
    panel._validate_configuration_live()
    assert not panel._configuration_errors
    panel.set_sem_segmentation_config(snapshot)
    assert controls["context_dim"].value() == 127
    panel.set_model("FrameUnet")
    assert panel._configuration_errors
    assert "divisible" in panel._configuration_errors[0][1]


def test_recognition_ignores_stale_training_errors_and_keeps_editable_values(panel):
    panel.sem_segmentation_controls["target_boundary"].setChecked(True)
    panel.sem_segmentation_controls["target_boundary_kernel"].setValue(4)
    snapshot = panel.get_sem_segmentation_config()
    panel.sync_business_logic_controls("recognition_only")
    panel._validate_configuration_live()
    assert not panel._configuration_errors
    _, training, recognition = build_workflow_parameters(
        MainWindowState(work_mode="recognition_only", model_path="model.pt"),
        SettingsState(sem_segmentation_config=snapshot, use_context_branch=True),
    )
    assert not training.supervision_targets.any_enabled()
    assert recognition.use_context_branch is None
    assert recognition.use_cross_attention is None
    assert panel.get_sem_segmentation_config()["targets"]["basic"]["boundary_kernel_size"] == 4
    panel.sync_business_logic_controls("train_only")
    panel._validate_configuration_live()
    assert panel._configuration_errors


def test_training_ignores_inactive_recognition_values_without_changing_snapshot():
    snapshot = build_sem_segmentation_config({}).to_dict()
    snapshot["active_learning"].update(enabled=True, max_exports_per_run=0)
    original = deepcopy(snapshot)
    settings = SettingsState(model="EfficientUNet", sem_segmentation_config=snapshot)
    build_workflow_parameters(MainWindowState(work_mode="train_only"), settings)
    assert snapshot == original
    with pytest.raises(ValueError, match="export and ROI limits"):
        build_workflow_parameters(MainWindowState(work_mode="train_and_recognition"), settings)


def test_early_stopping_names_effective_source_in_both_languages(panel):
    for language in ("ru", "en"):
        panel.set_ui_language(language)
        panel.early_stopping_check_box.setChecked(True)
        panel.validation_check_box.setChecked(False)
        panel._sync_early_stopping_controls(True)
        assert not panel.early_stopping_control_warning.isHidden()
        assert ("обучающих" if language == "ru" else "training control") in panel.early_stopping_control_warning.text()
        panel.validation_check_box.setChecked(True)
        panel.validation_mode_combo.setCurrentIndex(panel.validation_mode_combo.findData("external"))
        panel._sync_early_stopping_controls(True)
        assert ("отдельная" if language == "ru" else "external") in panel.early_stopping_control_warning.text()
    panel.set_ui_language("ru")


def test_capability_catalog_matches_runtime_constructor_contracts():
    from neuralimage.model.NeuralNetwork.registrator import (
        AUXILIARY_PREDICTION_MODEL_NAMES,
        CONTEXT_MODEL_NAMES,
        model_supports_init_kwarg,
    )

    for names in get_registered_model_names_by_type().values():
        for name in names:
            assert model_supports_init_kwarg(name, "supervision_heads") == (name in AUXILIARY_PREDICTION_MODEL_NAMES)
            assert model_supports_init_kwarg(name, "use_context_branch") == (name in CONTEXT_MODEL_NAMES)


def test_effective_ui_validation_does_not_import_torch():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from neuralimage.configuration.effective_sem_config import build_effective_sem_config; "
            "build_effective_sem_config({}, work_mode='train_only', model_name='FrameUnet', validation_enabled=False); "
            "assert 'torch' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize("artifact_version", [1, 2])
def test_checkpoint_context_remains_authoritative_for_recognition(tmp_path, artifact_version):
    import torch
    from neuralimage.model.NeuralNetwork.registrator import create_model
    from neuralimage.model.NeuralNetwork.model_io import load_model_artifact, save_model_artifact
    from neuralimage.model.NeuralNetwork.model_train_and_recognition_parts.resolve_context_branch_settings import (
        ResolveContextBranchSettingsMixin,
    )

    kwargs = dict(
        local_crop_size=(32, 32),
        context_crop_size=(96, 64),
        context_input_size=(32, 32),
        context_branch_channels=(4, 8, 16, 32),
        local_base_channels=4,
        use_context_branch=True,
        use_cross_attention=False,
        attention_dim=8,
        attention_heads=1,
    )
    model = create_model("FrameUnet", 1, **kwargs)
    path = tmp_path / f"context-v{artifact_version}.pt"
    save_model_artifact(model, path, model_name="FrameUnet", input_channels=1, model_kwargs=kwargs)
    if artifact_version == 1:
        payload = torch.load(path, weights_only=True)
        payload["version"] = 1
        payload.pop("metadata")
        torch.save(payload, path)
    loaded = load_model_artifact(path)
    stale = build_sem_segmentation_config({}).to_dict()
    _, _, recognition = build_workflow_parameters(
        MainWindowState(work_mode="recognition_only", model_path=str(path)),
        SettingsState(
            model="EfficientUNet",
            sem_segmentation_config=stale,
            use_context_branch=False,
            context_crop_size=(8, 8),
            context_input_size=(8, 8),
        ),
    )
    runtime = SimpleNamespace(_parameters=recognition, _bus=SimpleNamespace(publish=lambda *_args: None))
    ResolveContextBranchSettingsMixin._resolve_context_branch_settings(runtime, loaded)
    assert runtime._use_context_branch is True
    assert runtime._use_cross_attention is False
    assert runtime._context_crop_size == (96, 64)
    assert runtime._context_input_size == (32, 32)


def test_auxiliary_filter_in_panel_lists_catalog_capable_models(panel):
    from neuralimage.model.NeuralNetwork.registrator import AUXILIARY_PREDICTION_MODEL_NAMES

    panel.set_model("EfficientUNet")
    selector = panel.architecture_selector
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    listed = [selector.model.itemData(i) for i in range(selector.model.count())]
    assert [name for name in listed if name != "EfficientUNet"] == [
        "FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch",
    ]
    assert set(AUXILIARY_PREDICTION_MODEL_NAMES) == {"FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch"}
    assert panel.get_selected_model() == "EfficientUNet"
    selector.model.setCurrentIndex(selector.model.findData("FrameUnet"))
    assert "доп. выходы" in selector.description.text()
    # Метка видна и без фильтра по способности — это и есть вторая половина A+.
    selector.category.setCurrentIndex(selector.category.findData("all"))
    assert "доп. выходы" in selector.description.text()


def test_auxiliary_filter_does_not_enable_selector_without_catalog_architecture(panel):
    # Режим «только распознавание»: архитектура читается из файла, селектор неактивен.
    # Проверяется состояние после синхронизации редактора модели: сама смена режима
    # (`sync_business_logic_controls`) активность селектора не обновляет. Этот сценарий
    # здесь НЕ покрыт и осознанно оставлен как пробел — см. docs/quality/test-gaps.md.
    panel.sync_business_logic_controls("recognition_only")
    panel._sync_model_editor()
    assert panel.architecture_selector.isEnabled() is False
    assert panel.architecture_selector.category.findData("auxiliary") >= 0
    panel.sync_business_logic_controls("train_only")
    panel._sync_model_editor()
    assert panel.architecture_selector.isEnabled() is True
