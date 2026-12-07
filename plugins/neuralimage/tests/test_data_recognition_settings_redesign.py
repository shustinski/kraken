"""Regression coverage for the shared data and inference settings workflow."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import QApplication

from neuralimage.view.settings_panel import SettingsPanel
from neuralimage.lib.ui_texts import get_ui_language, set_ui_language


@pytest.fixture
def panel(monkeypatch, tmp_path):
    monkeypatch.setenv("NEURALIMAGE_SETTINGS_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    language = get_ui_language()
    widget = SettingsPanel()
    widget.connect_internal_signals()
    yield widget
    widget.close()
    widget.deleteLater()
    app.processEvents()
    set_ui_language(language)


def test_linked_size_cannot_change_training_and_source_link_navigates(panel):
    panel.train_patch_size_widget.set_target_size(256, 320)
    panel.sync_patch_sizes_check_box.setChecked(True)
    assert panel.recognition_tab_patch_size_widget.target_size() == QSize(256, 320)
    assert not panel.recognition_tab_patch_size_widget.isEnabled()
    panel.recognition_tab_patch_size_widget.set_target_size(400, 500)
    assert panel.train_patch_size_widget.target_size() == QSize(256, 320)
    assert panel.recognition_tab_patch_size_widget.target_size() == QSize(256, 320)
    panel.show_settings_page("recognition")
    panel.recognition_size_source_button.click()
    assert panel.settings_tabs.currentWidget() is panel.data_page
    assert panel._settings_cards["data_source"].is_expanded()


def test_custom_size_and_recognition_only_are_independent(panel):
    panel.train_patch_size_widget.set_target_size(256, 320)
    panel.recognition_custom_size_radio.click()
    assert not panel.sync_patch_sizes_check_box.isChecked()
    assert panel.recognition_tab_patch_size_widget.isEnabled()
    panel.recognition_tab_patch_size_widget.set_target_size(512, 640)
    assert panel.recognition_patch_size_widget.target_size() == QSize(512, 640)
    assert panel.train_patch_size_widget.target_size() == QSize(256, 320)
    panel.recognition_linked_size_radio.click()
    panel.sync_business_logic_controls("recognition_only")
    assert panel.sync_patch_sizes_check_box.isChecked()
    assert panel.recognition_size_source_widget.isHidden()
    assert panel.recognition_tab_patch_size_widget.isEnabled()
    panel.recognition_tab_patch_size_widget.set_target_size(384, 448)
    panel._sync_patch_size_controls()
    assert panel.recognition_patch_size_widget.target_size() == QSize(384, 448)
    assert panel.train_patch_size_widget.target_size() == QSize(256, 320)
    panel.sync_business_logic_controls(None)
    assert panel.recognition_linked_size_radio.isChecked()
    assert panel.recognition_patch_size_widget.target_size() == QSize(256, 320)


def test_legacy_custom_and_random_size_config_remains_editable(panel):
    panel.sync_patch_sizes_check_box.setChecked(False)
    panel.recognition_patch_size_widget.set_target_size(448, 512)
    assert panel.recognition_custom_size_radio.isChecked()
    assert panel.recognition_tab_patch_size_widget.target_size() == QSize(448, 512)
    panel.random_patch_size_check_box.setChecked(True)
    assert not panel.recognition_linked_size_radio.isEnabled()
    assert panel.recognition_custom_size_radio.isChecked()
    assert panel.recognition_tab_patch_size_widget.isEnabled()
    assert panel.recognition_tab_patch_size_widget.target_size() == QSize(448, 512)


def test_threshold_radio_adapts_legacy_boolean_and_preserves_manual_value(panel):
    panel.recognition_binarize_output_check_box.setChecked(True)
    panel.recognition_threshold_spinbox.setValue(0.42)
    panel.recognition_use_auto_threshold_check_box.setChecked(True)
    assert panel.recognition_auto_threshold_radio.isChecked()
    assert not panel.recognition_threshold_spinbox.isEnabled()
    panel.recognition_manual_threshold_radio.click()
    assert not panel.recognition_use_auto_threshold_check_box.isChecked()
    assert panel.recognition_threshold_spinbox.isEnabled()
    assert panel.recognition_threshold_spinbox.value() == pytest.approx(0.42)
    panel.recognition_postprocess_check_box.setChecked(True)
    assert panel.recognition_postprocess_kernel_size_spinbox.isEnabled()
    panel.recognition_binarize_output_check_box.setChecked(False)
    assert not panel.recognition_threshold_mode_widget.isEnabled()
    assert not panel.recognition_postprocess_kernel_size_spinbox.isEnabled()


def test_crop_controls_and_real_preview_have_one_home(panel):
    card = panel._settings_cards["data_source"]
    for widget in (
        panel.train_patch_size_widget,
        panel.grid_sampling_radio,
        panel.random_sampling_radio,
        panel.shift_spinbox,
        panel.crops_per_image_spinbox,
        panel.augmentation_preview_button,
        panel.data_images_button,
        panel.data_labels_button,
    ):
        assert card.isAncestorOf(widget)
    panel.random_sampling_radio.click()
    assert panel.random_crop_check_box.isChecked()
    assert panel.crops_per_image_spinbox.isEnabled()
    assert not panel.shift_spinbox.isEnabled()
    panel.grid_sampling_radio.click()
    assert not panel.random_crop_check_box.isChecked()
    assert panel.shift_spinbox.isEnabled()
    assert not panel.crops_per_image_spinbox.isEnabled()
    calls = []
    panel.augmentation_preview_requested.connect(lambda: calls.append(True))
    panel.augmentation_preview_button.click()
    assert calls == [True]
    assert panel._settings_cards["validation_data"].isAncestorOf(panel.validation_mode_combo)


@pytest.mark.parametrize(
    "language,title,source",
    [
        ("ru", "Маска и порог", "Как при обучении"),
        ("en", "Mask and threshold", "Same as training"),
    ],
)
def test_recognition_cards_are_localized_and_registered(panel, language, title, source):
    panel.set_ui_language(language)
    assert panel._settings_cards["recognition_mask"].title() == title
    assert panel.recognition_linked_size_radio.text() == source
    assert ("пикс." if language == "ru" else "px") in panel.grid_sampling_radio.text()
    assert panel._card_page("recognition_mask") == "recognition"
    assert panel._card_page("recognition_output") == "recognition"
    assert panel._settings_cards["recognition_mask"].isAncestorOf(panel.recognition_threshold_spinbox)
    assert panel._settings_cards["recognition_output"].isAncestorOf(panel.recognition_jpeg_quality_spinbox)


def test_embedded_preview_renders_real_pair_and_returns_shared_editors(panel, tmp_path):
    import numpy as np
    from PIL import Image
    from neuralimage.lib.data_interfaces import (
        SampleCutMode,
        SampleGenerationSettings,
        SamplePrepareSettings,
        TrainingParameters,
    )
    from neuralimage.view.augmentation_preview_dialog import AugmentationPreviewDialog

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:40, 16:48] = 255
    Image.fromarray(image).save(images / "actual.png")
    Image.fromarray(mask).save(labels / "actual.png")
    parameters = TrainingParameters(
        image_path=images,
        label_path=labels,
        shuffle=False,
        validation=False,
        validation_percent=0,
        batch_size=1,
        cut_mode=SampleCutMode.online,
        colors=1,
        epochs=1,
        generation=SampleGenerationSettings(
            step=16, segment_size=(32, 32), channels=1, vertical_rotation=False, horizontal_rotation=False
        ),
        prepare=SamplePrepareSettings(),
    )
    normalization_parent = panel.sem_normalization_editor.parentWidget()
    augmentation_parent = panel.training_augmentation_editor.parentWidget()
    preview = AugmentationPreviewDialog(parameters, panel)
    preview.embed_in(panel.training_sample_preview_container)
    preview._refresh_preview()
    assert preview.parentWidget() is panel.training_sample_preview_container
    assert not preview.isWindow()
    assert panel.sem_normalization_editor.parentWidget() is normalization_parent
    assert panel.training_augmentation_editor.parentWidget() is augmentation_parent

    assert not preview._sidebar_restore
    assert preview._original_image_array.shape == (32, 32)
    assert preview._original_label_array.shape == (32, 32)
    assert preview.image_preview.pixmap() is not None
    assert not preview.image_preview.pixmap().isNull()
    assert preview.label_preview.pixmap() is not None
    assert not preview.label_preview.pixmap().isNull()
    index = preview._current_frame_index
    preview.next_button.click()
    assert preview._current_frame_index != index
    salt = preview._resample_salt
    preview.resample_button.click()
    assert preview._resample_salt == salt + 1
    preview.close()
    assert panel.sem_normalization_editor.parentWidget() is normalization_parent
    assert panel.training_augmentation_editor.parentWidget() is augmentation_parent
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert sip.isdeleted(preview)


@pytest.mark.parametrize("mode", ["recognition_only", "recognintion_only"])
def test_recognition_only_size_survives_state_save_restore_and_runtime_mapping(panel, mode):
    import json
    from dataclasses import asdict
    from types import SimpleNamespace
    from neuralimage.application.dto import MainWindowState, SettingsState
    from neuralimage.application.services.workflow_mapper import build_workflow_parameters
    from neuralimage.presenter.state_sync import apply_settings_to_panel, update_settings_window_state

    panel.model_type_init(["FrameUnet"])
    presenter = SimpleNamespace(
        settings_panel=panel,
        settings_state=SettingsState(
            model="FrameUnet", train_patch_size=(256, 320), recognition_patch_size=(448, 512), sync_patch_sizes=True
        ),
        main_window_state=MainWindowState(work_mode=mode),
        view=SimpleNamespace(is_batch_preview_enabled=lambda: False, is_recursive_file_search_enabled=lambda: False),
    )
    apply_settings_to_panel(presenter)
    assert panel.recognition_tab_patch_size_widget.target_size() == QSize(448, 512)
    panel.recognition_tab_patch_size_widget.set_target_size(384, 448)
    update_settings_window_state(presenter)
    assert presenter.settings_state.recognition_patch_size == (384, 448)
    assert presenter.settings_state.train_patch_size == (256, 320)
    assert presenter.settings_state.sync_patch_sizes
    presenter.settings_state = SettingsState(**json.loads(json.dumps(asdict(presenter.settings_state))))
    apply_settings_to_panel(presenter)
    assert panel.recognition_tab_patch_size_widget.target_size() == QSize(384, 448)
    _, _, recognition = build_workflow_parameters(presenter.main_window_state, presenter.settings_state)
    assert recognition.part_size == (384, 448)
    presenter.main_window_state.work_mode = "train_and_recognition"
    _, _, recognition = build_workflow_parameters(presenter.main_window_state, presenter.settings_state)
    assert recognition.part_size == (256, 320)


def test_overlap_change_emits_settings_update(panel):
    changed = []
    panel.optimizer_settings_changed.connect(lambda: changed.append(True))
    panel.overlap_spinbox.setValue(panel.overlap_spinbox.value() + 1)
    assert changed == [True]


def test_training_preview_ignores_inactive_model_configuration(panel):
    from types import SimpleNamespace
    from neuralimage.application.dto import MainWindowState, SettingsState
    from neuralimage.presenter.main_presenter_parts.open_augmentation_preview import OpenAugmentationPreviewMixin

    config = panel.get_sem_segmentation_config()
    config["context"] = {"enabled": True, "fusion": "invalid"}
    config["inference_uncertainty"] = {"enabled": True, "method": "invalid"}
    presenter = SimpleNamespace(
        _update_main_window_state=lambda: None,
        _update_settings_window_state=lambda: None,
        settings_panel=SimpleNamespace(get_sem_segmentation_config=lambda: config),
        settings_state=SettingsState(model="FrameUnet", sem_segmentation_config=config),
        main_window_state=MainWindowState(work_mode="train_only"),
    )
    training = OpenAugmentationPreviewMixin._training_preview_parameters(presenter)
    assert training.generation.segment_size == presenter.settings_state.sample_size
    assert presenter.settings_state.sem_segmentation_config == config
