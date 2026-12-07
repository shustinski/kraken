"""Stage navigation over the existing workflow controls (one source of state)."""

from __future__ import annotations

from html import escape
from pathlib import Path

from neuralimage.application.services.validation import ProcessingStartIssue

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from neuralimage.lib.data_interfaces import WorkMode
from neuralimage.infrastructure.checkpoint_metadata import CheckpointMetadata
from neuralimage.view.checkpoint_metadata import CheckpointMetadataReader


STAGES = ("mode", "paths", "data", "training", "recognition", "run")
STAGE_LABELS = {
    "ru": (
        "Режим работы",
        "Файлы и папки",
        "Подготовка данных",
        "Модель и обучение",
        "Распознавание",
        "Запуск и выполнение",
    ),
    "en": (
        "Work mode",
        "Files and folders",
        "Data preparation",
        "Model and training",
        "Recognition",
        "Run and execution",
    ),
}
START_ISSUE_UI = {
    "epochs": ("Set an epoch count greater than zero.", "setting:epochs_spinbox"),
    "mode": ("Choose a work mode.", "mode"),
    "model": ("Choose an existing model file.", "path:model_path"),
    "source": ("Choose an existing source image folder.", "path:lbl_source"),
    "result": ("Choose an existing output folder.", "path:lbl_result"),
    "sample": ("Choose an existing training image folder.", "path:sample_path"),
    "label": ("Choose an existing training label folder.", "path:label_path"),
    "validation_image": ("Choose an existing validation image folder.", "setting:validation_image_path_label"),
    "validation_label": ("Choose an existing validation label folder.", "setting:validation_label_path_label"),
    "optimizer": ("The selected Muon optimizer is unavailable.", "setting:optimizer_type"),
}


class WorkflowNavigationMixin:
    def _setup_workflow_navigation(self) -> None:
        self._current_stage = "mode"
        self._selecting_stage = False
        self._start_blockers: list[str] = []
        self._start_issues: list[ProcessingStartIssue] | None = None
        self._configuration_issues: list[tuple[str | None, str]] = []
        self._start_blocker_targets: list[str] = []
        self._start_blocker_overrides: dict[str, str] = {}
        self._settings_content = None
        self._stage_pages: dict[str, QWidget] = {}
        self._stage_layouts: dict[str, QVBoxLayout] = {}
        root = QWidget()
        root_layout = QHBoxLayout(root)
        self.workflow_steps = QListWidget()
        self.workflow_steps.setObjectName("workflowSteps")
        self.workflow_steps.setMinimumWidth(210)
        self.workflow_steps.setMaximumWidth(270)
        self.workflow_steps.setSpacing(4)
        self.workflow_steps.setTextElideMode(Qt.TextElideMode.ElideRight)
        root_layout.addWidget(self.workflow_steps)
        self.workflow_stack = QStackedWidget()
        root_layout.addWidget(self.workflow_stack, 1)
        for key in STAGES:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setSizeHint(QSize(210, 62))
            self.workflow_steps.addItem(item)
            page = QWidget()
            page.setObjectName(f"workflowStage_{key}")
            layout = QVBoxLayout(page)
            layout.setAlignment(Qt.AlignmentFlag.AlignTop)
            self._stage_pages[key] = page
            self._stage_layouts[key] = layout
            self.workflow_stack.addWidget(page)

        # Moving the actual controls keeps all presenter bindings and saved values.
        self._stage_layouts["mode"].addWidget(self.work_mode_group)
        self._stage_layouts["mode"].addWidget(self.simple_workflows_group)
        mode_layout = self.work_mode_group.layout()
        buttons = [
            self.rb_train_and_recognition,
            self.rb_recognition,
            self.rb_train_only,
            self.rb_continue_training,
            self.rb_further_train_model,
        ]
        for button in buttons:
            mode_layout.removeWidget(button)
        # A vertical list fits narrow windows and long translated mode names.
        choices = QVBoxLayout()
        for button in buttons:
            choices.addWidget(button)
        mode_layout.addLayout(choices)
        paths = QFormLayout()
        paths.addRow(self.source_title_label, self.source_path_row)
        paths.addRow(self.result_title_label, self.lbl_result)
        self._stage_layouts["paths"].addLayout(paths)
        self._stage_layouts["paths"].addWidget(self.sample_path_group)
        model = QFormLayout()
        model.addRow(self.model_title_label, self.model_path)
        self._stage_layouts["training"].addLayout(model)
        self.checkpoint_hint = QLabel()
        self.checkpoint_hint.setWordWrap(True)
        self._stage_layouts["training"].addWidget(self.checkpoint_hint)
        self.checkpoint_metadata_label = QLabel()
        self.checkpoint_metadata_label.setWordWrap(True)
        self.checkpoint_metadata_label.setTextFormat(Qt.TextFormat.PlainText)
        self.checkpoint_metadata_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._stage_layouts["training"].addWidget(self.checkpoint_metadata_label)
        self._checkpoint_metadata: CheckpointMetadata | None = CheckpointMetadata(status="empty")
        self._checkpoint_metadata_path = ""
        self._checkpoint_reader = CheckpointMetadataReader(self)
        self._checkpoint_reader.changed.connect(self._checkpoint_metadata_changed)
        self.run_readiness = QLabel()
        self.run_readiness.setWordWrap(True)
        self.run_readiness.setTextFormat(Qt.TextFormat.RichText)
        self.run_readiness.linkActivated.connect(self._navigate_start_blocker)
        self._stage_layouts["run"].addWidget(self.run_readiness)
        self._stage_layouts["run"].addWidget(self.buttons_row)
        self._stage_layouts["run"].addWidget(self.progress_group)
        self.progress_group.show()
        self.monitor_tabs = QTabWidget()
        self.monitor_tabs.addTab(self.preview_group, "")
        metrics_scroll = QScrollArea()
        metrics_scroll.setWidgetResizable(True)
        metrics_scroll.setWidget(self.metrics_panel.widget())
        self.monitor_tabs.addTab(metrics_scroll, "")
        self.monitor_tabs.addTab(self.log_dock.widget(), "")
        self._stage_layouts["run"].addWidget(self.monitor_tabs, 1)
        for dock in (self.metrics_panel, self.log_dock):
            dock.setWidget(None)
            dock.hide()
            self.removeDockWidget(dock)
        for action, index in ((self._metrics_toggle_action, 1), (self._log_toggle_action, 2)):
            if action is not None:
                action.setCheckable(False)
                action.triggered.connect(lambda _checked=False, tab=index: self._show_monitor_tab(tab))
        self.workflow_steps.currentRowChanged.connect(self._workflow_row_changed)
        if self.settings_dock is not None and hasattr(self.settings_dock, "settings_tabs"):
            self._settings_content = self.settings_dock.widget()
            self._settings_content.setParent(self._stage_pages["data"])
            self.settings_dock.setWidget(None)
            self.settings_dock.hide()
            self.removeDockWidget(self.settings_dock)
            self.settings_dock.settings_tabs.tabBar().hide()
            self.settings_dock.settings_page_requested.connect(self.show_workflow_stage)
        old_content = self._central_scroll.takeWidget()
        old_content.setParent(root)
        old_content.hide()
        # Each settings/metrics/log page owns its scrolling. The navigation and
        # preview remain constrained to the visible window instead of inheriting
        # the tallest inactive page's size.
        old_scroll = self.takeCentralWidget()
        old_scroll.setParent(root)
        old_scroll.hide()
        self.setCentralWidget(root)
        if self.queue_dock.objectName() not in self._restored_dock_sizes and not self.queue_dock.isFloating():
            self.resizeDocks([self.queue_dock], [self.queue_dock.minimumHeight()], Qt.Orientation.Vertical)
        self._central_scroll = None
        self._central_content = root
        for preview in (self.preview_image_label, self.preview_label_label, self.preview_output_label):
            preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        if self._settings_toggle_action is not None:
            self._settings_toggle_action.setVisible(False)
        self._translate_workflow_navigation()
        self.show_workflow_stage("mode")

    def _workflow_row_changed(self, row: int) -> None:
        if row >= 0:
            self.show_workflow_stage(STAGES[row])

    def show_workflow_stage(self, stage: str) -> None:
        if stage == "base":
            stage = "data"
        if stage not in STAGES or self._selecting_stage:
            return
        item = self.workflow_steps.item(STAGES.index(stage))
        if not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            return
        self._selecting_stage = True
        try:
            self._current_stage = stage
            self.workflow_steps.setCurrentRow(STAGES.index(stage))
            self.workflow_stack.setCurrentWidget(self._stage_pages[stage])
            if self._settings_content is not None:
                show_settings = stage in {"data", "training", "recognition"}
                show_settings = show_settings and not (
                    stage == "training" and self._current_work_mode == WorkMode.recognition_only.value
                )
                self._settings_content.setVisible(show_settings)
                if show_settings:
                    self._stage_layouts[stage].addWidget(self._settings_content, 1)
                    self.settings_dock.show_settings_page(stage)
            self.metrics_panel.hide()
            self.log_dock.hide()
            self.runtime_status_widget.setVisible(stage == "run")
            if stage == "training":
                self._request_checkpoint_metadata(refresh=True)
        finally:
            self._selecting_stage = False

    def _update_workflow_stages(self) -> None:
        if not hasattr(self, "workflow_steps"):
            return
        mode = self._current_work_mode
        training_only = mode in {WorkMode.train_only.value, WorkMode.continue_training.value}
        recognition_only = mode == WorkMode.recognition_only.value
        for key in STAGES:
            applicable = not ((key == "recognition" and training_only) or (key == "data" and recognition_only))
            item = self.workflow_steps.item(STAGES.index(key))
            flags = item.flags()
            item.setFlags(flags | Qt.ItemFlag.ItemIsEnabled if applicable else flags & ~Qt.ItemFlag.ItemIsEnabled)
        for widget in (self.source_title_label, self.source_path_row, self.result_title_label, self.lbl_result):
            widget.setVisible(not training_only)
        self.checkpoint_hint.setVisible(recognition_only)
        self.checkpoint_metadata_label.setVisible(
            mode
            in {
                WorkMode.recognition_only.value,
                WorkMode.continue_training.value,
                WorkMode.further_training.value,
            }
        )
        self._translate_workflow_navigation()
        if not self.workflow_steps.currentItem().flags() & Qt.ItemFlag.ItemIsEnabled:
            self.show_workflow_stage("run")
        else:
            self.show_workflow_stage(self._current_stage)

    def _translate_workflow_navigation(self) -> None:
        if not hasattr(self, "workflow_steps"):
            return
        language = self._ui_language
        for index, title in enumerate(
            ("Превью", "Метрики", "Журнал") if language == "ru" else ("Preview", "Metrics", "Log")
        ):
            self.monitor_tabs.setTabText(index, title)
        labels = STAGE_LABELS[language]
        for index, label in enumerate(labels):
            if index == 3 and self._current_work_mode == WorkMode.recognition_only.value:
                label = "Обученная модель" if language == "ru" else "Trained model"
            self.workflow_steps.item(index).setText(f"{index + 1:02d}  {label}")
        self.checkpoint_hint.setText(
            "Выберите файл обученной модели. Настройки обучения в этом режиме не используются."
            if language == "ru"
            else "Choose a trained model file. Training settings are not used in this mode."
        )
        self._render_checkpoint_metadata()
        if self._start_issues is not None:
            self.set_start_issues(self._start_issues, self._configuration_issues)
        else:
            self.set_start_blockers(self._start_blockers, self._start_blocker_overrides)

    def set_start_issues(
        self,
        issues: list[ProcessingStartIssue],
        configuration_issues: list[tuple[str | None, str]],
    ) -> None:
        self._start_issues = list(issues)
        self._configuration_issues = list(configuration_issues)
        self._request_checkpoint_metadata()
        messages = []
        targets = {}
        for issue in issues:
            english, target = START_ISSUE_UI[issue.code]
            message = issue.message if self._ui_language == "ru" else english
            messages.append(message)
            targets[message] = target
        for key, message in configuration_issues:
            messages.append(message)
            targets[message] = f"setting:sem:{key}" if key else "training"
        self.set_start_blockers(messages, targets)

    def set_start_blockers(self, blockers: list[str], targets: dict[str, str] | None = None) -> None:
        self._start_blockers = list(blockers)
        self._start_blocker_overrides = dict(targets or {})
        self._start_blocker_targets = [self._start_blocker_overrides.get(message, "training") for message in blockers]
        if not hasattr(self, "run_readiness"):
            return
        russian = self._ui_language == "ru"
        counts = {key: 0 for key in STAGES}
        for target in self._start_blocker_targets:
            counts[self._blocker_stage(target)] += 1
        labels = STAGE_LABELS[self._ui_language]
        for index, stage in enumerate(STAGES):
            item = self.workflow_steps.item(index)
            label = labels[index]
            summary = self._workflow_stage_summary(stage)
            if stage == "training" and self._current_work_mode == WorkMode.recognition_only.value:
                label = "Обученная модель" if russian else "Trained model"
            if counts[stage]:
                label += f"  ({counts[stage]})"
                summary = next(
                    message
                    for message, target in zip(blockers, self._start_blocker_targets)
                    if self._blocker_stage(target) == stage
                )
            if not item.flags() & Qt.ItemFlag.ItemIsEnabled:
                summary = "Не используется" if russian else "Not used"
            item.setText(f"{index + 1:02d}  {label}\n      {summary}")
            item.setToolTip(summary)
        if not blockers:
            self.run_readiness.setText("Готово к запуску" if russian else "Ready to run")
            return
        heading = "Для запуска проверьте:" if russian else "Before starting, check:"
        messages = blockers
        reasons = "<br>".join(
            f'• <a href="{escape(target, quote=True)}">{escape(message)}</a>'
            for message, target in zip(messages, self._start_blocker_targets)
        )
        self.run_readiness.setText(f"<b>{heading}</b><br>{reasons}")

    def _workflow_stage_summary(self, stage: str) -> str:
        russian = self._ui_language == "ru"
        missing = "Не выбрано" if russian else "Not selected"
        if stage == "mode":
            modes = {
                WorkMode.train_only.value: self.rb_train_only,
                WorkMode.continue_training.value: self.rb_continue_training,
                WorkMode.train_and_recognition.value: self.rb_train_and_recognition,
                WorkMode.recognition_only.value: self.rb_recognition,
                WorkMode.further_training.value: self.rb_further_train_model,
            }
            button = modes.get(self._current_work_mode)
            return button.text() if button is not None else missing
        if stage == "paths":
            paths = [self.sample_path.text(), self.lbl_source.text(), self.lbl_result.text()]
            return " · ".join(Path(path).name or path for path in paths if path.strip()) or missing
        panel = self.settings_dock
        if stage == "training":
            if self.model_path.isEnabled() and self.model_path.text().strip():
                if self._checkpoint_metadata is not None and self._checkpoint_metadata.architecture:
                    return self._checkpoint_metadata.architecture
                return Path(self.model_path.text()).name
            return panel.get_selected_model() or missing if panel is not None else missing
        if stage in {"data", "recognition"} and panel is not None:
            prefix = "train" if stage == "data" else "recognition"
            width = getattr(panel, f"{prefix}_patch_x_size").value()
            height = getattr(panel, f"{prefix}_patch_y_size").value()
            return f"{width} × {height} px"
        if stage == "run":
            running = sum(item.get("status") == "in_progress" for item in self._queue_items)
            queued = sum(item.get("status") == "waiting" for item in self._queue_items)
            if running or queued:
                return (
                    f"Выполняется: {running} · ожидает: {queued}"
                    if russian
                    else f"Running: {running} · queued: {queued}"
                )
            if self._start_blockers:
                return "Есть незаполненные параметры" if russian else "Inputs need attention"
            return "Готово к запуску" if russian else "Ready to run"
        return missing

    def _show_monitor_tab(self, index: int) -> None:
        self.show_workflow_stage("run")
        self.monitor_tabs.setCurrentIndex(index)

    def _request_checkpoint_metadata(self, *, refresh: bool = False) -> None:
        uses_checkpoint = self._current_work_mode in {
            WorkMode.recognition_only.value,
            WorkMode.continue_training.value,
            WorkMode.further_training.value,
        }
        self._checkpoint_reader.request(self.model_path.text() if uses_checkpoint else "", refresh=refresh)

    def _checkpoint_metadata_changed(self, filename: str, result: CheckpointMetadata | None) -> None:
        self._checkpoint_metadata_path = filename
        self._checkpoint_metadata = result
        self._render_checkpoint_metadata()
        self._translate_workflow_navigation()

    def _render_checkpoint_metadata(self) -> None:
        russian = self._ui_language == "ru"
        result = self._checkpoint_metadata
        if not self._checkpoint_metadata_path:
            text = "Файл модели не выбран." if russian else "No model file selected."
        elif result is None:
            text = "Чтение архитектуры из файла…" if russian else "Reading architecture from file…"
        elif result.architecture:
            title = "Архитектура из файла" if russian else "Architecture from file"
            text = f"{title}: {result.architecture}"
            if result.input_channels is not None:
                text += f"\n{'Входных каналов' if russian else 'Input channels'}: {result.input_channels}"
            if result.context:
                context_labels = {
                    "local_crop_size": ("Локальный фрагмент", "Local patch"),
                    "context_input_size": ("Вход контекстной ветви", "Context input size"),
                    "context_size": ("Размер контекста", "Context size"),
                    "context_patch_size": ("Окно контекста", "Context window"),
                    "local_patch_size": ("Локальное окно", "Local window"),
                    "input_size": ("Входное окно", "Input window"),
                }
                for entry in result.context:
                    key, _, value = entry.partition(":")
                    title = context_labels[key][0 if russian else 1]
                    text += f"\n{title}:{value}"
        else:
            messages = {
                "reader_unavailable": (
                    "Архитектура неизвестна: локальный модуль чтения недоступен.",
                    "Architecture unknown: the local reader is unavailable.",
                ),
                "unavailable": (
                    "Архитектура неизвестна: файл недоступен.",
                    "Architecture unknown: the file is unavailable.",
                ),
                "changed": (
                    "Архитектура неизвестна: файл изменился во время чтения. Откройте этап снова.",
                    "Architecture unknown: the file changed while reading. Reopen this stage.",
                ),
            }
            text = messages.get(
                result.status,
                (
                    "Архитектура неизвестна: в файле нет доступных безопасных метаданных.",
                    "Architecture unknown: no safely readable metadata in this file.",
                ),
            )[0 if russian else 1]
        if self._checkpoint_metadata_path:
            text += f"\n{'Источник' if russian else 'Source'}: {self._checkpoint_metadata_path}"
        self.checkpoint_metadata_label.setText(text)
        self.checkpoint_metadata_label.setToolTip(result.detail if result is not None else "")

    def _blocker_stage(self, target: str) -> str:
        if target.startswith("path:"):
            return "training" if target == "path:model_path" else "paths"
        if target.startswith("setting:"):
            key = target.partition(":")[2]
            registry = getattr(self.settings_dock, "_settings_registry", {})
            return registry.get(key, {}).get("page", "data" if key.startswith("validation_") else "training")
        return target if target in STAGES else "training"

    def _navigate_start_blocker(self, target: str) -> None:
        self.show_workflow_stage(self._blocker_stage(target))
        key = target.partition(":")[2]
        if target.startswith("path:"):
            getattr(self, key).setFocus(Qt.FocusReason.ShortcutFocusReason)
        elif target.startswith("setting:") and self.settings_dock is not None:
            if key in self.settings_dock._settings_registry:
                self.settings_dock._navigate_to_setting(key)
            elif hasattr(self.settings_dock, key):
                widget = getattr(self.settings_dock, key)
                for field_key, item in self.settings_dock._settings_registry.items():
                    if item["widget"] is widget:
                        self.settings_dock._navigate_to_setting(field_key)
                        return
                self.settings_dock._scroll_area.ensureWidgetVisible(widget)
                widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
