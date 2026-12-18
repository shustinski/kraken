"""settings_panel: sync patch size controls."""
from __future__ import annotations
from typing import Iterable
from collections.abc import Mapping
from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import QGroupBox
from neuralimage.lib.ui_texts import get_ui_language
from neuralimage.model.NeuralNetwork.registrator import AUXILIARY_PREDICTION_MODEL_NAMES, CONTEXT_MODEL_NAMES
from neuralimage.view.settings_panel_widgets import (
    NoWheelComboBox,
    SlidingPanel,  # noqa: F401 - compatibility re-export from neuralimage.view
    )


class SyncPatchSizeControlsMixin:
    def _sync_patch_size_controls(self, _index: int | None = None) -> None:
        if getattr(self, '_patch_size_sync_guard', False):
            return
        self._patch_size_sync_guard = True
        try:
            random_enabled = (
                self._training_controls_applicable
                and bool(self.random_patch_size_check_box.isChecked())
            )
            if random_enabled and self.sync_patch_sizes_check_box.isChecked():
                self.sync_patch_sizes_check_box.setChecked(False)
            self.sync_patch_sizes_check_box.setEnabled(
                self._recognition_controls_applicable and not random_enabled
            )
            patch_sync = (
                self._training_controls_applicable
                and bool(self.sync_patch_sizes_check_box.isChecked())
                and not random_enabled
            )
            if patch_sync:
                train_x = int(self.train_patch_x_size.value())
                train_y = int(self.train_patch_y_size.value())
                if self.recognition_patch_size_widget.target_size() != QSize(train_x, train_y):
                    self.recognition_patch_size_widget.set_target_size(
                        train_x,
                        train_y,
                    )
            self._set_field_enabled(
                self.recognition_patch_size_widget,
                self._recognition_controls_applicable and not patch_sync,
            )
            self._set_field_enabled(
                self.recognition_tab_patch_size_widget,
                self._recognition_controls_applicable and not patch_sync,
            )
            self.recognition_size_source_widget.setVisible(self._training_controls_applicable)
            self.recognition_linked_size_radio.setEnabled(self._recognition_controls_applicable and not random_enabled)
            self.recognition_custom_size_radio.setEnabled(self._recognition_controls_applicable)
            self.recognition_linked_size_radio.setChecked(patch_sync)
            self.recognition_custom_size_radio.setChecked(not patch_sync)
            self.recognition_size_source_button.setVisible(patch_sync)
            self._sync_patch_size_layout(random_enabled=random_enabled, patch_sync=patch_sync)
        finally:
            self._patch_size_sync_guard = False

    def _sync_recognition_patch_copy_from_primary(self, width: int, height: int) -> None:
        if self._recognition_patch_copy_sync_guard:
            return
        if self.recognition_tab_patch_size_widget.target_size() == QSize(width, height):
            return
        self._recognition_patch_copy_sync_guard = True
        try:
            self.recognition_tab_patch_size_widget.set_target_size(width, height)
        finally:
            self._recognition_patch_copy_sync_guard = False

    def _sync_recognition_patch_primary_from_copy(self, width: int, height: int) -> None:
        if self._recognition_patch_copy_sync_guard:
            return
        self._recognition_patch_copy_sync_guard = True
        try:
            random_enabled = (
                self._training_controls_applicable
                and bool(self.random_patch_size_check_box.isChecked())
            )
            patch_sync = (
                self._training_controls_applicable
                and bool(self.sync_patch_sizes_check_box.isChecked())
                and not random_enabled
            )
            if patch_sync:
                # Even programmatic changes to the read-only copy cannot alter
                # the source used by training.
                self.recognition_tab_patch_size_widget.set_target_size(
                    self.train_patch_x_size.value(), self.train_patch_y_size.value()
                )
            else:
                self.recognition_patch_size_widget.set_target_size(width, height)
        finally:
            self._recognition_patch_copy_sync_guard = False
        self.optimizer_settings_changed.emit()

    def _on_recognition_size_source_changed(self, linked: bool) -> None:
        if not getattr(self, '_patch_size_sync_guard', False):
            self.sync_patch_sizes_check_box.setChecked(linked)

    def _show_training_patch_source(self) -> None:
        self.show_settings_page('data')
        self.data_settings_tabs.setCurrentIndex(0)
        self._settings_cards['data_source'].set_expanded(True)
        self._scroll_area.ensureWidgetVisible(self.patch_size_section_widget)
        self.train_patch_x_size.setFocus()

    @staticmethod
    def _normalize_model_group(values: Iterable[str] | str | None) -> list[str]:
        if values is None:
            return []
        if isinstance(values, str):
            return [values]
        try:
            return [str(name) for name in values]
        except TypeError:
            return []

    def _populate_model_combo(
        self,
        combo: NoWheelComboBox,
        models: list[str],
        *,
        select_first_model: bool = False,
    ) -> None:
        combo.clear()
        combo.addItem('-', '')
        for model_name in models:
            combo.addItem(model_name, model_name)
        if select_first_model and len(models) > 0:
            combo.setCurrentIndex(1)
        else:
            combo.setCurrentIndex(0)

    def _clear_model_combos(self, *, keep: NoWheelComboBox | None = None) -> None:
        for combo in (self.nn_model_type, self.deprecated_model_type, self.experimental_model_type):
            if combo is keep:
                continue
            if combo.count() > 0:
                combo.setCurrentIndex(0)

    @staticmethod
    def _combo_selected_model(combo: NoWheelComboBox, *, allow_placeholder: bool = False) -> str:
        current_data = combo.currentData()
        if current_data is not None:
            resolved = str(current_data).strip()
            if resolved or allow_placeholder:
                return resolved
        if not allow_placeholder and combo.currentIndex() <= 0:
            return ''
        return str(combo.currentText() or '').strip()

    def _sync_model_selection(self, source: NoWheelComboBox) -> None:
        if self._model_combo_guard:
            return
        self._model_combo_guard = True
        try:
            if source is self.nn_model_type:
                if self._combo_selected_model(source):
                    self._clear_model_combos(keep=source)
            elif source in {self.deprecated_model_type, self.experimental_model_type}:
                selected_model = self._combo_selected_model(source)
                if selected_model:
                    self._clear_model_combos(keep=source)
        finally:
            self._model_combo_guard = False
        self._sync_model_editor()

    def get_selected_model(self) -> str:
        deprecated_model = self._combo_selected_model(self.deprecated_model_type)
        if deprecated_model:
            return deprecated_model
        experimental_model = self._combo_selected_model(self.experimental_model_type)
        if experimental_model:
            return experimental_model
        return self._combo_selected_model(self.nn_model_type, allow_placeholder=True)

    def model_type_init(self, models: Iterable[str] | Mapping[str, Iterable[str]] | None) -> None:
        """Populate stable, deprecated, and experimental model selectors."""
        selected = self.get_selected_model()
        stable_models: list[str]
        deprecated_models: list[str]
        experimental_models: list[str]
        if isinstance(models, Mapping):
            stable_models = self._normalize_model_group(
                models.get('stable') or models.get('ModelType.stable') or models.get(None)
            )
            deprecated_models = self._normalize_model_group(models.get('deprecated'))
            experimental_models = self._normalize_model_group(models.get('experimental'))
            for key, values in models.items():
                key_name = str(getattr(key, 'value', key))
                if key_name == 'stable':
                    stable_models = self._normalize_model_group(values)
                elif key_name == 'deprecated':
                    deprecated_models = self._normalize_model_group(values)
                elif key_name == 'experimental':
                    experimental_models = self._normalize_model_group(values)
        else:
            stable_models = self._normalize_model_group(models)
            deprecated_models = []
            experimental_models = []

        self.models = list(stable_models)
        self.deprecated_models = list(deprecated_models)
        self.experimental_models = list(experimental_models)
        self._populate_model_combo(self.nn_model_type, self.models, select_first_model=bool(self.models))
        self._populate_model_combo(self.deprecated_model_type, self.deprecated_models)
        self._populate_model_combo(self.experimental_model_type, self.experimental_models)
        if selected:
            self.set_model(selected)
        self._sync_model_editor()

    def _sync_model_editor(self) -> None:
        if not hasattr(self, 'architecture_selector'):
            return
        russian = get_ui_language() == 'ru'
        self.architecture_selector.set_language(russian)
        self.architecture_selector.set_catalog(
            {'stable': self.models, 'experimental': self.experimental_models,
             'deprecated': self.deprecated_models}, self.get_selected_model(),
            auxiliary_names=[
                name
                for name in (*self.models, *self.experimental_models, *self.deprecated_models)
                if name in AUXILIARY_PREDICTION_MODEL_NAMES
            ],
        )
        self.architecture_selector.setEnabled(self._model_selector_applicable)
        for index, title in enumerate(('Архитектура', 'Предсказания', 'Обучение') if russian else
                                      ('Architecture', 'Predictions', 'Training')):
            self.training_sections.setTabText(index, title)
        selected = self.get_selected_model()
        context_supported = selected in CONTEXT_MODEL_NAMES
        context_group = self.sem_segmentation_section_groupboxes['context']
        context_group.setVisible(context_supported and self._model_selector_applicable)
        self.context_size_summary.setVisible(context_supported and self._model_selector_applicable)
        self.context_preview.setVisible(context_supported and self._model_selector_applicable)
        width, height = self.train_patch_x_size.value(), self.train_patch_y_size.value()
        sizes = getattr(self, '_model_context_sizes', {})
        local_size = sizes.get('local_crop_size') or (width, height)
        context_input = sizes.get('context_input_size') or local_size
        self.context_preview.local_size = local_size
        # The dataset resizes the full prepared frame, whose dimensions are not
        # available here. Do not present the legacy crop setting as actual extent.
        self.context_preview.context_size = (local_size[0] * 2, local_size[1] * 2)
        self.context_preview.update()
        local_text = f'{local_size[0]} × {local_size[1]}'
        input_text = f'{context_input[0]} × {context_input[1]}'
        self.context_size_summary.setText(
            (f'Локальный патч (оранжевый): {local_text}. Контекст (синий) — весь подготовленный кадр, '
             f'уменьшенный до {input_text}. Схема без масштаба и фактических координат патча.') if russian else
            (f'Local patch (orange): {local_text}. Context (blue): the full prepared frame '
             f'resized to {input_text}. Schematic, not to scale or actual patch coordinates.')
        )
        self.architecture_provenance_label.setText(
            ('Источник архитектуры: выбранная модель каталога.' if russian else
             'Architecture source: selected catalog model.') if self._model_selector_applicable else
            ('Архитектура и размеры контекста будут прочитаны из файла модели при запуске. '
             'Выбор каталога сохранён для нового обучения.' if russian else
             'Architecture and context sizes will be read from the model file at launch. '
             'The catalog selection is retained for new training.')
        )
        enabled = [
            control.title() for key, control in self.sem_segmentation_controls.items()
            if key.startswith('target_') and isinstance(control, QGroupBox) and control.isChecked()
        ]
        supervision = self._settings_cards['supervision']
        supervision.set_title('Дополнительные предсказания' if russian else 'Auxiliary predictions')
        mask_only = self._model_selector_applicable and bool(selected) and selected not in AUXILIARY_PREDICTION_MODEL_NAMES
        # Keep restored incompatible targets accessible so the user can clear them.
        supervision.setVisible(not mask_only or bool(enabled))
        self.predictions_summary.setText(
            ('Маска — основное предсказание. Дополнительные: ' if russian else
             'Mask is the main prediction. Auxiliary: ') + (', '.join(enabled) or ('нет' if russian else 'none'))
        )
        if mask_only and not enabled:
            self.predictions_summary.setText(
                f'{selected} формирует маску. Для этой архитектуры дополнительные предсказания недоступны.'
                if russian else f'{selected} predicts a mask. This architecture has no auxiliary predictions.'
            )
        if hasattr(self, 'configuration_status_button'):
            self._validate_configuration_live()
