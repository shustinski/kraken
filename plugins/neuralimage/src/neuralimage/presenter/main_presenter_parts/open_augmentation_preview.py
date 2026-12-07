"""main_presenter: open augmentation preview."""
from __future__ import annotations
from neuralimage.application.services import (
    build_workflow_parameters,
)


class OpenAugmentationPreviewMixin:
    def _training_preview_parameters(self):
        from dataclasses import replace
        from neuralimage.configuration import build_sem_segmentation_config

        self._update_main_window_state()
        self._update_settings_window_state()
        raw = self.settings_state.sem_segmentation_config
        preview_config = build_sem_segmentation_config({
            key: raw[key] for key in ('preprocessing', 'augmentation') if key in raw
        })
        settings = replace(self.settings_state, sem_segmentation_config=preview_config.to_dict())
        _mode, training, _recognition = build_workflow_parameters(self.main_window_state, settings)
        return training

    def _invalidate_training_sample_preview(self, *_args):
        preview = getattr(self, '_training_sample_preview', None)
        if preview is not None:
            self._training_sample_preview = None
            preview.close()

    def _open_training_sample_preview(self):
        try:
            training_parameters = self._training_preview_parameters()
        except (ValueError, OSError) as error:
            self.view.show_warning.emit(str(error))
            return
        from neuralimage.view.augmentation_preview_dialog import AugmentationPreviewDialog

        existing_dialog = getattr(self, '_augmentation_preview_dialog', None)
        if existing_dialog is not None:
            existing_dialog.close()
            self._augmentation_preview_dialog = None
        self._invalidate_training_sample_preview()
        preview = AugmentationPreviewDialog(training_parameters, self.settings_panel)
        preview.embed_in(self.settings_panel.training_sample_preview_container)
        self._training_sample_preview = preview

    def _open_recognition_preview(self):
        from pathlib import Path

        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QFileDialog
        from neuralimage.lib.data_interfaces import WorkMode
        from neuralimage.lib.ui_texts import get_ui_language
        from neuralimage.remote.ui import remote_url
        from neuralimage.view.recognition_preview import RecognitionPreviewDialog

        self._update_main_window_state()
        self._update_settings_window_state()
        state = self.main_window_state
        ru = get_ui_language() == 'ru'
        model = Path(state.model_path)
        if state.work_mode != WorkMode.recognition_only.value or not model.is_file():
            path, _ = QFileDialog.getOpenFileName(
                self.view,
                'Обученная модель для пробного кадра' if ru else 'Trained model for the preview',
                str(model.parent),
            )
            if not path:
                return
            model = Path(path)
        path, _ = QFileDialog.getOpenFileName(
            self.view, 'Кадр для проверки' if ru else 'Select a preview frame',
            state.source_folder, 'Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)',
        )
        if path:
            frame = Path(path)
            previous = self.view.findChild(RecognitionPreviewDialog)
            if previous is not None:
                previous.close()
            dialog = RecognitionPreviewDialog(frame, model, self.view)
            try:
                url = remote_url()
                session = getattr(self, '_local_preview_session', None)
                if url and session is not None:
                    session.close()
                elif not url and session is None:
                    from neuralimage.infrastructure.local_preview_session import LocalPreviewSession

                    session = self._local_preview_session = LocalPreviewSession()
                show_result = dialog.run_frame(frame, model, self.settings_state, url, session)
            except (ValueError, OSError) as error:
                self.view.show_warning.emit(str(error))
                show_result = False
            if show_result:
                # Keep the result available while the user edits the next settings.
                self.settings_panel.optimizer_settings_changed.connect(dialog.mark_stale)
                self.settings_panel.sample_size_changed.connect(dialog.mark_stale)
                self.view.sample_type_changed.connect(dialog.mark_stale)
                dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                dialog.show()
            else:
                dialog.deleteLater()

    def _on_batch_preview_visibility_changed(self, enabled: bool):
        self.settings_state.show_batch_preview = bool(enabled)

    def _open_augmentation_preview(self):
        self._invalidate_training_sample_preview()
        try:
            training_parameters = self._training_preview_parameters()
        except (ValueError, OSError) as error:
            self.view.show_warning.emit(str(error))
            return
        from neuralimage.view.augmentation_preview_dialog import AugmentationPreviewDialog

        existing_dialog = getattr(self, '_augmentation_preview_dialog', None)
        if existing_dialog is not None:
            try:
                existing_dialog.close()
            finally:
                self._augmentation_preview_dialog = None

        dialog = AugmentationPreviewDialog(training_parameters, self.settings_panel)
        dialog.apply_to_main_requested.connect(self._apply_augmentation_preview_settings)
        dialog.destroyed.connect(lambda *_args: setattr(self, '_augmentation_preview_dialog', None))
        self._augmentation_preview_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
