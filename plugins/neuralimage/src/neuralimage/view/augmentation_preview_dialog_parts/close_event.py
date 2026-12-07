"""augmentation_preview_dialog: close event."""
from __future__ import annotations
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QGroupBox,
    QVBoxLayout,
    QWidget,
)
from neuralimage.augmentations import (
    PCBDefectAugmentor as PCBDefectAugmentor,
)
from neuralimage.configuration import (
    build_sem_segmentation_config,
)


class CloseEventMixin:
    def _build_shared_training_transform_groups(self) -> tuple[QGroupBox, QGroupBox]:
        return self._panel.sem_normalization_editor, self._panel.training_augmentation_editor

    def _attach_sidebar_widget(self, widget: QGroupBox, layout: QVBoxLayout) -> None:
        old_parent = widget.parentWidget()
        old_layout = old_parent.layout() if old_parent is not None else None
        index: int | None = None
        if old_layout is not None:
            index = old_layout.indexOf(widget)
            if index >= 0:
                old_layout.removeWidget(widget)
        layout.addWidget(widget)
        self._sidebar_restore.append((widget, old_parent, old_layout, index))

    def _restore_sidebar_widgets(self) -> None:
        for widget, old_parent, old_layout, index in reversed(self._sidebar_restore):
            current_parent = widget.parentWidget()
            if current_parent is not None:
                current_layout = current_parent.layout()
                if current_layout is not None:
                    current_layout.removeWidget(widget)
            if old_layout is not None and index is not None and index >= 0:
                widget.setParent(old_parent)
                if isinstance(old_layout, QVBoxLayout):
                    old_layout.insertWidget(index, widget)
                else:
                    old_layout.addWidget(widget)
            elif old_parent is not None:
                widget.setParent(old_parent)
        self._sidebar_restore.clear()

    def embed_in(self, container: QWidget) -> None:
        """Reuse the real preview in Data without taking ownership of editors."""
        self._restore_sidebar_widgets()
        self.setParent(container, Qt.WindowType.Widget)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.main_splitter.widget(1).hide()
        self.sample_list_group.hide()
        self.apply_to_main_button.hide()
        self.mode_label.hide()
        self.setMaximumHeight(320)
        self.image_preview.setMinimumSize(100, 100)
        self.label_preview.setMinimumSize(100, 100)
        self.sample_label.setWordWrap(True)
        # Move the source filename out of the navigation row so a dock can shrink.
        self.sample_label.parentWidget().layout().insertWidget(1, self.sample_label)
        self.prev_button.setText('<')
        self.next_button.setText('>')
        self.prev_button.setFixedWidth(28)
        self.next_button.setFixedWidth(28)
        if self._is_russian_ui:
            self._texts = dict(self._texts)
            self._texts['status_hold_template'] = 'Вариант №{variant}. {preview_mode}. Удерживайте среднюю кнопку мыши, чтобы увидеть оригинал.'
            self.label_group.setTitle('Разметка')
        self.resample_button.setText('Другой фрагмент' if self._is_russian_ui else 'Another fragment')
        self.full_image_check_box.setChecked(False)
        container.layout().addWidget(self)
        self.show()

    def closeEvent(self, event) -> None:
        self._remote_preview_serial = getattr(self, "_remote_preview_serial", 0) + 1
        self._pending_preview = None
        self._restore_sidebar_widgets()
        super().closeEvent(event)

    def _current_sem_config(self):
        raw = self._panel.get_sem_segmentation_config()
        return build_sem_segmentation_config({
            key: raw[key] for key in ('preprocessing', 'augmentation') if key in raw
        })

    def _on_sem_pipeline_changed(self) -> None:
        self._prepared_arrays_cache.clear()
        self._cutter_length_cache.clear()
        self._sync_sem_pipeline_editor_visibility()
        self._rebuild_frame_plan()
        self._refresh_preview()

    def _sync_sem_pipeline_editor_visibility(self) -> None:
        self._panel._sync_sem_segmentation_controls()
