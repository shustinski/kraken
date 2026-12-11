"""Engineering work planning through the Hub service boundary."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextvars import copy_context
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

from PyQt6.QtCore import QDateTime, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDateTimeEdit,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread
from kraken_hub.presentation.qt.work_frame_issue import (
    IssuePlannedFrames, issuable_frame_scope, issue_participant_text, issue_recipients, issued_frame_participants, update_issue_button,
)
from kraken_hub.presentation.qt.work_kind_labels import work_kind_selector
from kraken_manager.domain.planning import (
    WORK_ITEM_TRANSITIONS,
    WorkItemState,
    WorkPlan,
    WorkPlanState,
    WorkScope,
)
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.domain.work_orders import WorkKind, WorkOrder, WorkOrderState


class WorkPlanningDialog(QDialog):
    def __init__(
        self,
        service,
        principal,
        project_id: str,
        parent=None,
        *,
        language="Русский",
        background_workers=None,
        initial_work: tuple[str, str] | None = None,
        issue_planned_frames: IssuePlannedFrames | None = None,
        matrix_scope: tuple[str, tuple[tuple[int, int], ...]] | None = None,
        open_work_frames: Callable[[str, WorkScope], bool] | None = None,
        open_issued_work: Callable[[WorkOrder], None] | None = None,
        cancel_issued_work: Callable[[WorkOrder], None] | None = None,
    ):
        super().__init__(parent)
        self.service, self.principal, self.project_id = service, principal, str(project_id)
        self.language = language
        self.plan: WorkPlan | None = None
        self._worker = None
        self._background_workers = background_workers
        self._pending_command = None
        self._performer_names, self._layer_names = {}, {}
        self._available_layers = []
        self._project = None
        self._evidence_versions = {}
        self._evidence_context = None
        self._evidence_picker = None
        self._issue_planned_frames = issue_planned_frames
        self._issue_recipients = frozenset()
        self._issued_participants = {}
        self._matrix_scope = matrix_scope
        self._open_work_frames = open_work_frames
        self._open_issued_work = open_issued_work
        self._cancel_issued_work = cancel_issued_work
        self._project_actor_id = principal.id
        self._recipient_performer_ids = set()
        self._viewed_scope = None
        self.setWindowTitle(self._t("Планы восстановления", "Recovery plans"))
        self.resize(1050, 750)
        root = QVBoxLayout(self)
        self.controls = QWidget(self)
        layout = QVBoxLayout(self.controls)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.controls)
        root.addWidget(scroll)
        row = QHBoxLayout()
        self.plans = QComboBox()
        self.plans.setObjectName("workPlans")
        row.addWidget(self.plans, 1)
        self.plan_title = QLineEdit()
        self.plan_title.setPlaceholderText(self._t("Название нового плана", "New plan title"))
        row.addWidget(self.plan_title, 1)
        self.create_button = self._button(row, "Создать план", "Create plan", self.create_plan)
        self.refresh_button = self._button(row, "Обновить", "Refresh", self.refresh)
        self.board_button = self._button(row, "Доска работ", "Work board", self.open_board)
        self.board_button.setEnabled(hasattr(service, "work_plan_analytics"))
        layout.addLayout(row)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        self.plan_tabs = QTabWidget()
        layout.addWidget(self.plan_tabs, 1)
        self.tasks_page = QWidget()
        self.task_form_page = QWidget()
        management_page = QWidget()
        tasks_layout = QVBoxLayout(self.tasks_page)
        task_form_layout = QVBoxLayout(self.task_form_page)
        management_layout = QVBoxLayout(management_page)
        self.plan_tabs.addTab(self.tasks_page, self._t("Задачи плана", "Plan tasks"))
        self.plan_tabs.addTab(self.task_form_page, self._t("Добавить задачу", "Add task"))
        self.plan_tabs.addTab(management_page, self._t("Управление планом", "Manage plan"))
        structure = QHBoxLayout()
        self.dependency_button = self._button(
            structure, "Добавить зависимость…", "Add dependency…", self._add_dependency,
        )
        self.milestone_button = self._button(
            structure, "Добавить веху…", "Add milestone…", self._add_milestone,
        )
        self.workflow_button = self._button(
            structure, "Правила переходов…", "Transition rules…", self._configure_workflow,
        )
        self.package_button = QPushButton(self._t("Пакет работ…", "Work package…"))
        package_menu = QMenu(self.package_button)
        self.package_selected = package_menu.addAction(self._t("Выбранная задача", "Selected task"))
        self.package_selected.triggered.connect(lambda: self._export_package(selected=True))
        package_menu.addAction(self._t("Все задачи плана", "All tasks in plan")).triggered.connect(
            lambda: self._export_package(selected=False),
        )
        self.package_button.setMenu(package_menu)
        structure.addWidget(self.package_button)
        self.structure_summary = QLabel()
        self.structure_summary.setWordWrap(True)
        structure.addWidget(self.structure_summary, 1)
        management_layout.addLayout(structure)
        row = QHBoxLayout()
        self.templates = QComboBox()
        self.templates.setObjectName("workTemplates")
        self.templates.setPlaceholderText(self._t("Выберите шаблон", "Choose a template"))
        row.addWidget(self.templates, 1)
        self.new_template_button = self._button(
            row, "Создать шаблон", "Create template", lambda: self.edit_template(False)
        )
        self.edit_template_button = self._button(
            row, "Новая версия шаблона", "New template version", lambda: self.edit_template(True)
        )
        self.apply_template_button = self._button(
            row, "Сформировать работы", "Generate work items", self.apply_template
        )
        supported = hasattr(service, "list_work_templates") and hasattr(service, "save_work_template")
        self.new_template_button.setEnabled(supported)
        self.edit_template_button.setEnabled(supported)
        self.apply_template_button.setEnabled(supported)
        management_layout.addLayout(row)
        row = QHBoxLayout()
        self.activate_button = self._button(row, "Активировать", "Activate", lambda: self.transition("active"))
        self.complete_button = self._button(
            row, "Завершить план", "Complete plan", lambda: self.transition("completed")
        )
        self.cancel_button = self._button(row, "Отменить план", "Cancel plan", lambda: self.transition("cancelled"))
        self.delete_button = self._button(row, "Удалить план", "Delete plan", self.delete_plan)
        self.baseline_button = self._button(
            row, "Зафиксировать базовый план", "Capture baseline", self.capture_baseline
        )
        management_layout.addLayout(row)
        self.items = QTableWidget(0, 6)
        self.items.setObjectName("workItems")
        self.items.setHorizontalHeaderLabels(
            [
                self._t("Работа", "Work"),
                self._t("Состояние", "State"),
                self._t("Исполнитель", "Performer"),
                self._t("Прогресс, %", "Progress, %"),
                self._t("Трудозатраты, ч", "Effort, hours"),
                self._t("Слои", "Layers"),
            ]
        )
        self.items.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.items.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.items.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.items.horizontalHeader().setStretchLastSection(False)
        self.items.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 100), (2, 150), (3, 90), (4, 110), (5, 160)):
            self.items.setColumnWidth(column, width)
        tasks_layout.addWidget(self.items, 1)
        reference_row = QHBoxLayout()
        self.work_number = QLabel()
        self.work_number.setObjectName("workReferenceLabel")
        reference_row.addWidget(self.work_number)
        self.issue_button = self._button(reference_row, "Выдать работу…", "Issue work…", self._issue_selected)
        self.issue_button.setVisible(issue_planned_frames is not None)
        self.issue_button.setEnabled(False)
        self.view_frames_button = self._button(reference_row, "Просмотреть кадры", "View frames", self._view_frames)
        self.view_frames_button.setVisible(open_work_frames is not None)
        self.confirm_viewed_button = self._button(
            reference_row, "Подтвердить просмотр", "Confirm viewed", self._confirm_viewed,
        )
        self.confirm_viewed_button.setEnabled(False)
        self.copy_work_link = self._button(reference_row, "Копировать ссылку", "Copy work link", self._copy_work_link)
        self.duplicate_work = self._button(reference_row, "Дублировать задачу", "Duplicate work", self._duplicate_work)
        self.edit_work = self._button(reference_row, "Редактировать…", "Edit…", self._edit_work)
        self.archive_work = self._button(reference_row, "В архив", "Archive", self._set_archive)
        self.transfer_work = self._button(
            reference_row, "Перенести в другой план…", "Move to another plan…", self._transfer_work,
        )
        self.transfer_work.setVisible(callable(getattr(service, "transfer_work_item", None)))
        reference_row.addStretch()
        tasks_layout.addLayout(reference_row)
        self.issue_participants = QLabel()
        self.issue_participants.setWordWrap(True)
        tasks_layout.addWidget(self.issue_participants)
        self.issued_actions = QWidget()
        issued_row = QHBoxLayout(self.issued_actions)
        issued_row.setContentsMargins(0, 0, 0, 0)
        self.issued_reviews = QComboBox()
        self.issued_reviews.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.issued_reviews.currentIndexChanged.connect(self._update_issued_actions)
        issued_row.addWidget(self.issued_reviews)
        self.open_issued_button = self._button(
            issued_row, "Открыть в Contour", "Open in Contour", self._open_linked_review,
        )
        self.cancel_issued_button = self._button(
            issued_row, "Отменить выданную проверку", "Cancel issued review", self._cancel_linked_review,
        )
        issued_row.addStretch()
        tasks_layout.addWidget(self.issued_actions)
        form = QFormLayout()
        self.item_title = QLineEdit()
        self.item_type = work_kind_selector(self._t)
        self.item_description = QTextEdit()
        self.item_description.setMaximumHeight(62)
        self.performer = QComboBox()
        self.performer.setObjectName("planningPerformer")
        self.responsible = QComboBox()
        self.responsible.setObjectName("planningResponsible")
        self.layer_ids = QListWidget()
        self.layer_ids.setObjectName("planningLayers")
        self.layer_ids.setMaximumHeight(70)
        self.layer_ids.setToolTip(self._t("Без выбранных слоёв — весь проект", "No layers selected means the whole project"))
        self.criterion_description = QLineEdit()
        self.viewing_only = QCheckBox(self._t("Только просмотр — без файла результата", "Viewing only — no result file"))
        self.viewing_only.setChecked(matrix_scope is not None)
        self.matrix_scope_hint = QLabel()
        self.matrix_scope_hint.setWordWrap(True)
        if matrix_scope:
            self.matrix_scope_hint.setText(self._t(
                f"Из матрицы выбрано кадров: {len(matrix_scope[1])}",
                f"Frames selected in the matrix: {len(matrix_scope[1])}",
            ))
            self.criterion_description.setText(self._t(
                "Выбранные кадры просмотрены.",
                "Selected frames have been viewed.",
            ))
        self.matrix_scope_hint.setVisible(matrix_scope is not None)
        self.template_frames = QLineEdit()
        self.template_frames.setPlaceholderText("1,1; 2,1")
        form.addRow(self._t("Новая работа", "New work"), self.item_title)
        form.addRow(self._t("Тип задачи", "Work type"), self.item_type)
        form.addRow(self._t("Описание", "Description"), self.item_description)
        form.addRow(self._t("Исполнитель", "Performer"), self.performer)
        form.addRow(self._t("Ответственный", "Responsible person"), self.responsible)
        form.addRow(self._t("Слои (без выбора — весь проект)", "Layers (none means whole project)"), self.layer_ids)
        form.addRow(self.matrix_scope_hint)
        form.addRow(self.viewing_only)
        form.addRow(
            self._t("Обязательный критерий приёмки", "Required acceptance criterion"), self.criterion_description
        )
        template_form = QFormLayout()
        template_form.addRow(self._t("Кадры для шаблона (X,Y; X,Y)", "Template frames (X,Y; X,Y)"), self.template_frames)
        management_layout.addLayout(template_form)
        management_layout.addStretch(1)
        task_form_layout.addLayout(form)
        row = QHBoxLayout()
        self.add_button = self._button(row, "Добавить работу", "Add work", self.add_item)
        self.assign_button = self._button(row, "Назначить выбранную работу", "Assign selected work", self.assign)
        task_form_layout.addLayout(row)
        task_form_layout.addStretch(1)
        row = QHBoxLayout()
        self.target_state = QComboBox()
        row.addWidget(self.target_state)
        self.reason = QLineEdit()
        self.reason.setMaxLength(4000)
        row.addWidget(self.reason, 1)
        self.move_button = self._button(row, "Изменить состояние", "Change state", self.move_item)
        self.percent = QDoubleSpinBox()
        self.percent.setRange(0, 100)
        self.percent.setSuffix(" %")
        row.addWidget(self.percent)
        self.effort = QDoubleSpinBox()
        self.effort.setRange(0, 1_000_000)
        self.effort.setSuffix(self._t(" ч", " h"))
        row.addWidget(self.effort)
        self.progress_button = self._button(row, "Сохранить прогресс", "Save progress", self.record_progress)
        tasks_layout.addLayout(row)
        row = QHBoxLayout()
        self.criteria = QComboBox()
        row.addWidget(self.criteria, 1)
        self.evidence = QLineEdit()
        self.evidence.setReadOnly(True)
        self.evidence.setPlaceholderText(self._t("Версии ещё не выбраны", "No versions selected"))
        row.addWidget(self.evidence, 1)
        self.evidence_button = self._button(row, "Выбрать версии…", "Choose versions…", self.choose_evidence)
        self.clear_evidence_button = self._button(row, "Очистить", "Clear", self.clear_evidence)
        self.satisfy_button = self._button(row, "Подтвердить критерий", "Satisfy criterion", self.satisfy_criterion)
        tasks_layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.buttons.rejected.connect(self.reject)
        root.addWidget(self.buttons)
        self.plans.currentIndexChanged.connect(self.load_selected_plan)
        self.items.itemSelectionChanged.connect(self._selection_changed)
        self.target_state.currentIndexChanged.connect(self._update_move_button)
        self.reason.textChanged.connect(self._update_move_button)
        self.criteria.currentIndexChanged.connect(self._criterion_selected)
        self.performer.currentIndexChanged.connect(self._assignment_changed)
        self.item_type.currentIndexChanged.connect(self._viewing_kind_changed)
        self.layer_ids.itemChanged.connect(self._viewing_kind_changed)
        self.refresh(initial_work)

    def _t(self, ru, en):
        return en if self.language == "English" else ru

    def _button(self, row, ru, en, callback):
        button = QPushButton(self._t(ru, en))
        button.clicked.connect(lambda _checked=False: callback())
        row.addWidget(button)
        return button

    def _run(self, call, callback):
        if self._worker is not None:
            return
        self.controls.setEnabled(False)
        self.buttons.setEnabled(False)
        self.status.setText(self._t("Выполнение…", "Working…"))
        worker = _BackgroundCallThread(partial(copy_context().run, call), parent=self)
        self._worker = worker
        if self._background_workers is not None:
            self._background_workers.add(worker)

        def succeeded(result):
            try:
                callback(result)
                self.status.setText(self._t("Сохранено / загружено", "Saved / loaded"))
            except Exception as exc:
                self.status.setText(str(exc))

        def finished():
            if self._background_workers is not None:
                self._background_workers.discard(worker)
            self._worker = None
            self.controls.setEnabled(True)
            self.buttons.setEnabled(True)

        worker.succeeded.connect(succeeded)
        worker.failed.connect(lambda message: self.status.setText(self._t("Ошибка: ", "Error: ") + message))
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def reject(self):
        if self._worker is None and not (self._evidence_picker and self._evidence_picker._worker):
            super().reject()

    def closeEvent(self, event):
        if self._worker is not None or (self._evidence_picker and self._evidence_picker._worker):
            event.ignore()
        else:
            super().closeEvent(event)

    def refresh(self, initial_work: tuple[str, str] | None = None):
        selected = initial_work[0] if initial_work else self.plan.id if self.plan else None

        def read_plans():
            plans = tuple(self.service.list_work_plans(self.project_id))
            chosen = selected
            if initial_work:
                source = next((plan for plan in plans if plan.id == selected), None)
                resolver = getattr(self.service, "resolve_work_item_reference", None)
                if source and callable(resolver) and any(r.item_id == initial_work[1] for r in source.item_redirects):
                    chosen = resolver(self.project_id, *initial_work).plan_id
            return plans, chosen

        def loaded(result):
            ((plans, chosen), templates, performers, layers, project, self._issue_recipients,
             self._issued_participants, self._project_actor_id) = result
            self._show_catalog(performers, layers, project)
            self._show_templates(templates)
            self.plans.blockSignals(True)
            self.plans.clear()
            for plan in plans:
                self.plans.addItem(plan.title, plan)
            index = next(
                (i for i in range(self.plans.count()) if self.plans.itemData(i).id == chosen),
                -1 if initial_work else 0,
            )
            self.plans.setCurrentIndex(index if self.plans.count() else -1)
            self.plans.blockSignals(False)
            if initial_work and (
                index < 0 or all(item.id != initial_work[1] for item in self.plans.currentData().items)
            ):
                self._show_plan(None)
                raise ValueError(self._t("Задача по ссылке недоступна", "This work link is unavailable"))
            self._show_plan(self.plans.currentData())
            if initial_work and self.plan and self.plan.id == chosen:
                self._select_work_item(initial_work[1])

        def read():
            plans, chosen = read_plans()
            performers = (
                self.service.list_project_performers(self.project_id, include_archived=True)
                if hasattr(self.service, "list_project_performers") else
                self.service.list_performers(include_archived=True) if hasattr(self.service, "list_performers") else ()
            )
            project = self.service.get_project(self.project_id) if hasattr(self.service, "get_project") else None
            actor = (self.service.project_session_principal(self.project_id, self.principal)
                     if hasattr(self.service, "project_session_principal") else self.principal)
            allowed = (
                issue_recipients(self.service, self.principal, self.project_id, performers)
                if self._issue_planned_frames else ()
            )
            linked = {order_id for plan in plans for item in plan.items for order_id in item.work_order_ids}
            participants = issued_frame_participants(self.service, project, linked, {str(p.id): p.name for p in performers})
            templates = self.service.list_work_templates(self.project_id) if hasattr(self.service, "list_work_templates") else ()
            layers = self.service.list_layers(self.project_id, include_archived=True) if hasattr(self.service, "list_layers") else ()
            return (plans, chosen), templates, performers, layers, project, allowed, participants, actor.id

        self._run(read, loaded)

    def _show_catalog(self, performers, layers, project):
        selected = self.performer.currentData()
        chosen_layers = set(self._selected_layers())
        if self._matrix_scope is not None:
            chosen_layers = {self._matrix_scope[0]}
        self._project = project
        self._performer_names = {str(p.id): p.name for p in performers}
        self._recipient_performer_ids = {
            str(p.id) for p in performers if p.active and getattr(p, "principal_id", None) == self._project_actor_id
        }
        self._layer_names = {str(layer.id): layer.name for layer in layers}
        for combo, previous in ((self.performer, selected), (self.responsible, self.responsible.currentData())):
            combo.clear()
            combo.addItem(self._t("Не назначен", "Unassigned"), None)
            for performer in performers:
                if performer.active:
                    combo.addItem(performer.name, str(performer.id))
            combo.setCurrentIndex(max(0, combo.findData(previous)))
        self.layer_ids.clear()
        self._available_layers = [layer for layer in layers if str(layer.state) != "archived"]
        for layer in self._available_layers:
            item = QListWidgetItem(layer.name)
            item.setData(Qt.ItemDataRole.UserRole, str(layer.id))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if str(layer.id) in chosen_layers else Qt.CheckState.Unchecked)
            self.layer_ids.addItem(item)
        self.layer_ids.setEnabled(self._matrix_scope is None)
        self._viewing_kind_changed()

    def _selected_layers(self):
        return [self.layer_ids.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.layer_ids.count())
            if self.layer_ids.item(i).checkState() == Qt.CheckState.Checked]

    def load_selected_plan(self):
        plan = self.plans.currentData()
        if plan:
            self._run(lambda: self.service.get_work_plan(self.project_id, plan.id), self._show_plan)

    def open_board(self):
        from kraken_hub.presentation.qt.work_plan_board import WorkPlanBoardDialog

        current = getattr(self, "_board_dialog", None)
        if current is not None and current.isVisible():
            current.raise_()
            return
        self._board_dialog = WorkPlanBoardDialog(
            self.service, self.principal, self.project_id, self, language=self.language,
            background_workers=self._background_workers, issue_planned_frames=self._issue_planned_frames,
            open_work_frames=self._open_work_frames,
        )
        self._board_dialog.board.framesIssued.connect(lambda: self.refresh())
        self._board_dialog.board.workItemActivated.connect(self.open_work_item)
        self._board_dialog.board.workPlansRequested.connect(lambda _: self._board_dialog.close())
        self._board_dialog.show()

    def open_work_item(self, plan_id, item_id):
        def loaded(plan):
            if plan is None or plan.deleted or all(item.id != item_id for item in plan.items):
                raise ValueError(self._t("Задача по ссылке недоступна", "This work link is unavailable"))
            self._show_plan(plan)
            self._select_work_item(item_id)
            self.show()
            self.raise_()

        def read():
            plan = self.service.get_work_plan(self.project_id, plan_id)
            resolver = getattr(self.service, "resolve_work_item_reference", None)
            if plan and callable(resolver) and any(entry.item_id == item_id for entry in plan.item_redirects):
                reference = resolver(self.project_id, plan_id, item_id)
                return self.service.get_work_plan(self.project_id, reference.plan_id)
            return plan

        self._run(read, loaded)

    def _select_work_item(self, item_id):
        for row in range(self.items.rowCount()):
            if self.items.item(row, 0).data(Qt.ItemDataRole.UserRole) == item_id:
                self.items.selectRow(row)
                self.items.scrollToItem(self.items.item(row, 0))
                break

    def _show_plan(self, plan):
        first_load = self.plan is None
        selected = self.selected_item()
        selected_id = selected.id if selected else None
        self.plan = plan
        self.delete_button.setEnabled(plan is not None)
        self.plan_tabs.setVisible(plan is not None)
        self.board_button.setVisible(plan is not None)
        if first_load and plan and (self._matrix_scope or not plan.items):
            self.plan_tabs.setCurrentWidget(self.task_form_page)
        self.items.blockSignals(True)
        self.items.setRowCount(0)
        if plan:
            index = next((i for i in range(self.plans.count()) if self.plans.itemData(i).id == plan.id), -1)
            self.plans.blockSignals(True)
            if index < 0:
                self.plans.addItem(plan.title, plan)
                index = self.plans.count() - 1
            self.plans.setItemData(index, plan)
            self.plans.setCurrentIndex(index)
            self.plans.blockSignals(False)
            self.summary.setText(
                f"{plan.title} · {self._state_label(plan.state)} · "
                + self._t("Ревизия", "Revision")
                + f" {plan.revision} · "
                + self._t("Базовых планов", "Baselines")
                + f": {len(plan.baselines)}"
            )
            for row, item in enumerate(plan.items):
                self.items.insertRow(row)
                values = [
                    item.title + (self._t(" · Архив", " · Archived") if item.archived else ""),
                    self._state_label(item.state) + (self._t(" · Кадры выданы", " · Frames issued") if item.work_order_ids else ""),
                    self._performer_names.get(str(item.assignment.performer_id), self._t("Недоступный исполнитель", "Unavailable performer")) if item.assignment else "—",
                    f"{item.progress.fraction * 100:g}",
                    f"{item.progress.actual_effort_hours:g}",
                    ", ".join(self._layer_names.get(str(identifier), self._t("Недоступный слой", "Unavailable layer")) for identifier in item.scope.layer_ids)
                        or self._t("Весь проект", "Whole project"),
                ]
                for col, value in enumerate(values):
                    cell = QTableWidgetItem(value)
                    cell.setToolTip(value)
                    cell.setData(Qt.ItemDataRole.UserRole, item.id)
                    self.items.setItem(row, col, cell)
                if item.id == selected_id:
                    self.items.selectRow(row)
            if self.items.rowCount() and not self.items.selectedItems():
                self.items.selectRow(0)
        else:
            self.summary.setText(self._t("Создайте план восстановления", "Create a recovery plan"))
        self.items.resizeColumnToContents(1)
        self.items.blockSignals(False)
        terminal = not plan or plan.state in {WorkPlanState.COMPLETED, WorkPlanState.CANCELLED}
        self.dependency_button.setEnabled(not terminal and len(plan.items) >= 2)
        self.milestone_button.setEnabled(not terminal and bool(plan.items))
        self.workflow_button.setEnabled(not terminal)
        self.package_button.setEnabled(bool(plan and plan.items))
        self._show_structure(plan)
        for button in (self.add_button, self.assign_button, self.baseline_button, self.cancel_button):
            button.setEnabled(not terminal)
        self.apply_template_button.setEnabled(not terminal and self.templates.currentData() is not None)
        self.activate_button.setEnabled(bool(plan and plan.state is WorkPlanState.DRAFT and plan.items))
        self.complete_button.setEnabled(bool(plan and plan.state is WorkPlanState.ACTIVE))
        self._selection_changed()

    def selected_item(self):
        row = self.items.currentRow()
        if self.plan and row >= 0 and self.items.item(row, 0):
            key = self.items.item(row, 0).data(Qt.ItemDataRole.UserRole)
            return next((item for item in self.plan.items if item.id == key), None)
        return None

    def _show_structure(self, plan):
        details = []
        summary = []
        if plan and plan.dependencies:
            names = {item.id: item.title for item in plan.items}
            details += [f"{names[edge.predecessor_id]} → {names[edge.successor_id]}" for edge in plan.dependencies]
            summary.append(self._t(f"Зависимостей {len(plan.dependencies)}", f"Dependencies {len(plan.dependencies)}"))
        if plan and plan.milestones:
            for milestone in plan.milestones:
                reached = plan.milestone_reached(milestone.id)
                details.append(f"{'✓' if reached else '○'} {milestone.title}")
            reached_count = sum(plan.milestone_reached(m.id) for m in plan.milestones)
            ratio = f"{reached_count}/{len(plan.milestones)}"
            summary.append(self._t(f"Вехи {ratio}", f"Milestones {ratio}"))
        self.structure_summary.setText(" · ".join(summary))
        self.structure_summary.setToolTip("\n".join(details))

    def _structure_editor(self, ru, en):
        editor = QDialog(self)
        editor.setWindowTitle(self._t(ru, en))
        form = QFormLayout(editor)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(editor.accept)
        buttons.rejected.connect(editor.reject)
        return editor, form, buttons

    def _add_dependency(self):
        editor, form, buttons = self._structure_editor("Добавить зависимость", "Add dependency")
        predecessor, successor = QComboBox(), QComboBox()
        for task in self.plan.items:
            label = f"{WorkReference(self.project_id, self.plan.id, task.id).short_label} · {task.title}"
            predecessor.addItem(label, task.id)
            successor.addItem(label, task.id)
        successor.setCurrentIndex(1)
        form.addRow(self._t("Сначала выполнить", "Complete first"), predecessor)
        form.addRow(self._t("Затем начать", "Start afterward"), successor)
        form.addRow(buttons)
        save = buttons.button(QDialogButtonBox.StandardButton.Save)

        def update():
            save.setEnabled(predecessor.currentData() != successor.currentData())

        predecessor.currentIndexChanged.connect(update)
        successor.currentIndexChanged.connect(update)
        if editor.exec() == QDialog.DialogCode.Accepted:
            self._mutate("add_dependency", {"dependency": {
                "predecessor_id": predecessor.currentData(),
                "successor_id": successor.currentData(),
            }})
        editor.deleteLater()

    def _add_milestone(self):
        editor, form, buttons = self._structure_editor("Добавить веху", "Add milestone")
        title = QLineEdit()
        tasks = QListWidget()
        for work in self.plan.items:
            row = QListWidgetItem(work.title)
            row.setData(Qt.ItemDataRole.UserRole, work.id)
            row.setCheckState(Qt.CheckState.Unchecked)
            tasks.addItem(row)
        dated = QCheckBox(self._t("Плановый срок", "Target date"))
        deadline = QDateTimeEdit(QDateTime.currentDateTime())
        deadline.setCalendarPopup(True)
        deadline.setEnabled(False)
        dated.toggled.connect(deadline.setEnabled)
        form.addRow(self._t("Название", "Title"), title)
        form.addRow(self._t("Задачи вехи", "Milestone tasks"), tasks)
        form.addRow(dated, deadline)
        form.addRow(buttons)
        save = buttons.button(QDialogButtonBox.StandardButton.Save)

        def selected():
            return [tasks.item(i).data(Qt.ItemDataRole.UserRole) for i in range(tasks.count())
                    if tasks.item(i).checkState() == Qt.CheckState.Checked]

        def update():
            save.setEnabled(bool(title.text().strip() and selected()))

        title.textChanged.connect(update)
        tasks.itemChanged.connect(update)
        update()
        if editor.exec() == QDialog.DialogCode.Accepted:
            data = {"title": title.text().strip(), "item_ids": selected()}
            if dated.isChecked():
                data["due_at"] = datetime.fromtimestamp(deadline.dateTime().toMSecsSinceEpoch() / 1000, UTC).isoformat()
            self._mutate("add_milestone", {"milestone": data})
        editor.deleteLater()

    def _configure_workflow(self):
        editor, form, buttons = self._structure_editor("Правила переходов плана", "Plan transition rules")
        editor.resize(670, 520)
        pairs = [(source, target) for source in WORK_ITEM_TRANSITIONS for target in sorted(WORK_ITEM_TRANSITIONS[source])]
        table = QTableWidget(len(pairs), 4)
        table.setHorizontalHeaderLabels((
            self._t("Из состояния", "From"), self._t("В состояние", "To"),
            self._t("Разрешить", "Allow"), self._t("Требовать причину", "Require reason"),
        ))
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        controls = []
        for index, (source, target) in enumerate(pairs):
            table.setItem(index, 0, QTableWidgetItem(self._state_label(source)))
            table.setItem(index, 1, QTableWidgetItem(self._state_label(target)))
            enabled, reason = QCheckBox(), QCheckBox()
            enabled.setChecked(target in self.plan.workflow.available(source))
            reason.setChecked(self.plan.workflow.requires_reason(source, target))
            mandatory = target == WorkItemState.BLOCKED
            reason.setEnabled(enabled.isChecked() and not mandatory)
            enabled.toggled.connect(lambda value, box=reason, always=mandatory: box.setEnabled(value and not always))
            table.setCellWidget(index, 2, enabled)
            table.setCellWidget(index, 3, reason)
            controls.append((enabled, reason))
        form.addRow(table)
        needs_estimate = QCheckBox(self._t("Требовать оценку перед началом работы", "Require estimate before starting"))
        needs_estimate.setChecked(self.plan.workflow.start_requires_estimate)
        form.addRow(needs_estimate)
        needs_deadline = QCheckBox(self._t("Требовать срок перед началом работы", "Require due date before starting"))
        needs_deadline.setChecked(self.plan.workflow.start_requires_deadline)
        form.addRow(needs_deadline)
        form.addRow(buttons)
        if editor.exec() == QDialog.DialogCode.Accepted:
            disabled, required = [], []
            for (source, target), (enabled, reason) in zip(pairs, controls, strict=True):
                pair = [source.value, target.value]
                if not enabled.isChecked():
                    disabled.append(pair)
                elif reason.isChecked() and target != WorkItemState.BLOCKED:
                    required.append(pair)
            self._mutate("configure_workflow", {
                "disabled": disabled,
                "reason_required": required,
                "start_requires_estimate": needs_estimate.isChecked(),
                "start_requires_deadline": needs_deadline.isChecked(),
            })
        editor.deleteLater()

    def _state_label(self, state):
        ru = {
            "draft": "Черновик",
            "active": "Активен",
            "completed": "Завершён",
            "planned": "Запланирована",
            "running": "Выполняется",
            "blocked": "Заблокирована",
            "in_review": "На проверке",
            "accepted": "Принята",
            "cancelled": "Отменена",
        }
        return self._t(ru.get(str(state), str(state)), str(state).replace("_", " "))

    def _selection_changed(self):
        item = self.selected_item()
        reference = self._work_reference()
        self.work_number.setText(reference.short_label if reference else "")
        self.copy_work_link.setEnabled(reference is not None)
        participants = issue_participant_text(item.work_order_ids, self._issued_participants, self._t) if item else ""
        if item and item.scope.frame_ids:
            n = len(item.scope.frame_ids)
            participants = "\n".join(filter(None, (self._t(f"Кадров в задаче: {n}", f"Frames in task: {n}"), participants)))
        responsible = item.responsible.performer_id if item and item.responsible else None
        if responsible:
            name = self._performer_names.get(responsible, responsible)
            participants = "\n".join(filter(None, (self._t(f"Ответственный: {name}", f"Responsible person: {name}"), participants)))
        self.issue_participants.setText(participants)
        self.issue_participants.setVisible(bool(participants))
        self.issued_reviews.blockSignals(True)
        self.issued_reviews.clear()
        for order_id in item.work_order_ids if item else ():
            details = self._issued_participants.get(order_id)
            if details and details.order.kind is WorkKind.VECTOR_REVIEW:
                self.issued_reviews.addItem(self._t(f"Проверка CIF · {details.recipient}",
                                                  f"CIF review · {details.recipient}"), details.order)
        self.issued_reviews.blockSignals(False)
        self._update_issued_actions()
        self._update_issue_action(item, reference)
        self.view_frames_button.setEnabled(bool(
            self._open_work_frames and item and (item.scope.frame_ids or item.is_frame_viewing)
        ))
        self._update_view_confirmation()
        plan_open = bool(self.plan and self.plan.state in {WorkPlanState.DRAFT, WorkPlanState.ACTIVE})
        self.duplicate_work.setEnabled(plan_open and item is not None)
        self.transfer_work.setEnabled(bool(
            plan_open and item and item.state in {WorkItemState.PLANNED, WorkItemState.BLOCKED}
            and item.progress.started_at is None and self._transfer_targets()
        ))
        self.archive_work.setEnabled(bool(item and item.state in {WorkItemState.ACCEPTED, WorkItemState.CANCELLED}))
        self.archive_work.setText(
            self._t("Восстановить из архива", "Restore from archive") if item and item.archived
            else self._t("В архив", "Archive")
        )
        self.edit_work.setEnabled(
            plan_open and item is not None and item.state in {WorkItemState.PLANNED, WorkItemState.BLOCKED}
            and item.progress.started_at is None
        )
        previous_criterion = self.criteria.currentData()
        self.target_state.clear()
        self.criteria.blockSignals(True)
        self.criteria.clear()
        active = bool(self.plan and self.plan.state is WorkPlanState.ACTIVE)
        if item:
            for state in sorted(self.plan.workflow.available(item.state)) if not item.archived else ():
                self.target_state.addItem(self._state_label(state), str(state))
            self.percent.setValue(item.progress.fraction * 100)
            self.effort.setValue(item.progress.actual_effort_hours)
            for criterion in item.criteria:
                self.criteria.addItem((self._t("Подтверждён: ", "Satisfied: ") if criterion.satisfied else "") + criterion.description, criterion.id)
            index = self.criteria.findData(previous_criterion)
            if index >= 0:
                self.criteria.setCurrentIndex(index)
        self.criteria.blockSignals(False)
        self._criterion_selected()
        self._update_move_button()
        self.progress_button.setEnabled(active and bool(item and item.state is WorkItemState.RUNNING))
        self.satisfy_button.setEnabled(
            active and bool(item and item.state is WorkItemState.IN_REVIEW) and self.criteria.count() > 0
        )
        self.evidence_button.setEnabled(bool(item and self._project is not None))
        self.clear_evidence_button.setEnabled(bool(self._evidence_versions))
        self._assignment_changed()
        self.package_selected.setEnabled(item is not None)

    def _export_package(self, *, selected):
        from kraken_manager.infrastructure.reports.work_package import write_work_package

        plan = self.plan
        item = self.selected_item() if selected else None
        if not plan or (selected and item is None):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, self._t("Сохранить пакет работ", "Save work package"),
            "Kraken-work.zip", self._t("Пакет работ (*.zip)", "Work package (*.zip)"),
        )
        if not path:
            return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".zip")
        self._run(lambda: write_work_package(
            destination, plan, item_ids=(item.id,) if item else None,
            project_name=getattr(self._project, "name", None),
            layer_names=self._layer_names, performer_names=self._performer_names,
        ), lambda _result: None)

    def _work_reference(self) -> WorkReference | None:
        item = self.selected_item()
        if item is not None and self.plan is not None:
            return WorkReference(self.project_id, self.plan.id, item.id)
        return None

    def _update_move_button(self):
        item = self.selected_item()
        target = self.target_state.currentData()
        active = self.plan is not None and self.plan.state is WorkPlanState.ACTIVE
        required = item is not None and target is not None and self.plan.workflow.requires_reason(
            item.state, WorkItemState(target),
        )
        self.reason.setPlaceholderText(
            self._t("Обязательная причина", "Required reason") if required else self._t("Причина перехода", "Reason")
        )
        self.move_button.setEnabled(bool(active and item and target and (not required or self.reason.text().strip())))

    def _update_issue_action(self, item, reference):
        responsible = item.responsible.performer_id if item and item.responsible else None
        can_issue = bool(
            item and self.plan and self._issue_planned_frames and self._project and self._project.state == "active"
            and issuable_frame_scope(
                self.plan.state, item.state, item.archived, item.scope.layer_ids, item.scope.frame_ids, item.work_order_ids,
            )
            and ((item.assignment.performer_id if item.assignment else None) in self._issue_recipients
                 or (responsible and responsible in self._issue_recipients))
        )
        update_issue_button(
            self.issue_button, self.service, reference if self._issue_planned_frames else None,
            can_issue=can_issue, translate=self._t,
        )

    def _issue_selected(self):
        reference = self._work_reference()
        if not reference or not self.issue_button.isEnabled():
            return
        if self._issue_planned_frames(reference):
            self.refresh((reference.plan_id, reference.item_id))
        else:
            self._update_issue_action(self.selected_item(), reference)

    def _update_issued_actions(self):
        order = self.issued_reviews.currentData()
        self.issued_actions.setVisible(order is not None)
        active = bool(order and order.state in {WorkOrderState.ISSUED, WorkOrderState.RUNNING})
        self.open_issued_button.setEnabled(bool(
            self._open_issued_work and active and order.assignee_id in self._recipient_performer_ids
        ))
        self.cancel_issued_button.setEnabled(bool(
            self._cancel_issued_work and active and order.created_by == self._project_actor_id
        ))

    def _open_linked_review(self):
        if self.open_issued_button.isEnabled():
            self._open_issued_work(self.issued_reviews.currentData())
            self.refresh()

    def _cancel_linked_review(self):
        if self.cancel_issued_button.isEnabled():
            self._cancel_issued_work(self.issued_reviews.currentData())
            self.refresh()

    def _viewing_kind_changed(self):
        ordinary = self.item_type.currentData() == "task" and len(self._selected_layers()) == 1
        self.viewing_only.setEnabled(ordinary)
        if not ordinary:
            self.viewing_only.setChecked(False)

    def _update_view_confirmation(self):
        item = self.selected_item()
        viewing = bool(item and item.is_frame_viewing)
        self.confirm_viewed_button.setVisible(viewing)
        self.confirm_viewed_button.setEnabled(bool(
            viewing and self.plan.state is WorkPlanState.ACTIVE
            and item.state in {WorkItemState.PLANNED, WorkItemState.RUNNING, WorkItemState.IN_REVIEW}
            and self._viewed_scope == (self.plan.id, item.id, item.scope, item.attempt)
        ))

    def _view_frames(self):
        item = self.selected_item()
        if not item or not (item.scope.frame_ids or item.is_frame_viewing) or self._open_work_frames is None:
            return
        try:
            if self._open_work_frames(self.project_id, item.scope):
                self._viewed_scope = (self.plan.id, item.id, item.scope, item.attempt)
                self._update_view_confirmation()
        except Exception as exc:
            self.status.setText(self._t("Ошибка: ", "Error: ") + str(exc))

    def _confirm_viewed(self):
        item = self.selected_item()
        if item and self.confirm_viewed_button.isEnabled():
            self._mutate("confirm_viewed", {"item_id": item.id})

    def _copy_work_link(self):
        reference = self._work_reference()
        if reference is not None:
            QApplication.clipboard().setText(str(reference))

    def _duplicate_work(self):
        item = self.selected_item()
        if item is None:
            return
        self._mutate(
            "duplicate_item",
            {"item_id": item.id, "title": self._t(f"Копия · {item.title}", f"Copy · {item.title}")},
            on_saved=lambda plan: self._select_new_item(plan, item.id),
        )

    def _set_archive(self):
        item = self.selected_item()
        if item is not None:
            self._mutate("set_item_archive", {"item_id": item.id, "archived": not item.archived})

    def _transfer_targets(self):
        return [
            plan for index in range(self.plans.count())
            if (plan := self.plans.itemData(index)).id != self.plan.id
            and plan.state in {WorkPlanState.DRAFT, WorkPlanState.ACTIVE}
        ] if self.plan else []

    def _transfer_work(self):
        item = self.selected_item()
        if item is None:
            return
        editor, form, buttons = self._structure_editor("Перенести задачу", "Move work")
        targets = QComboBox()
        for plan in self._transfer_targets():
            targets.addItem(plan.title, plan)
        form.addRow(self._t("План назначения", "Destination plan"), targets)
        form.addRow(buttons)
        if targets.count() and editor.exec() == QDialog.DialogCode.Accepted:
            source, target = self.plan, targets.currentData()
            args = {
                "source_plan_id": source.id, "target_plan_id": target.id, "item_id": item.id,
                "expected_revision": source.revision, "target_expected_revision": target.revision,
            }
            key = self._key("transfer_item", args)

            def saved(plans):
                previous, moved = plans
                for index in range(self.plans.count()):
                    if self.plans.itemData(index).id == previous.id:
                        self.plans.setItemData(index, previous)
                        break
                self._saved(moved)
                self._select_work_item(item.id)

            self._run(lambda: self.service.transfer_work_item(
                project_id=self.project_id, principal=self.principal, idempotency_key=key, **args,
            ), saved)
        editor.deleteLater()

    def _select_new_item(self, plan, source_id):
        existing_ids = {item.id for item in self.plan.items}
        self._saved(plan)
        item = next((item for item in plan.items if item.id not in existing_ids), None)
        self._select_work_item(item.id if item else source_id)

    def _edit_work(self):
        item = self.selected_item()
        if item is None:
            return
        editor = QDialog(self)
        editor.setWindowTitle(self._t("Редактирование задачи", "Edit work"))
        form = QFormLayout(editor)
        title = QLineEdit(item.title)
        kind = work_kind_selector(self._t)
        kind.setCurrentIndex(kind.findData(item.kind.value))
        description = QTextEdit()
        description.setPlainText(item.description)
        form.addRow(self._t("Название", "Title"), title)
        form.addRow(self._t("Тип задачи", "Work type"), kind)
        form.addRow(self._t("Описание", "Description"), description)
        responsible = QComboBox()
        responsible.setObjectName("editPlanningResponsible")
        for index in range(self.responsible.count()):
            responsible.addItem(self.responsible.itemText(index), self.responsible.itemData(index))
        original_responsible = item.responsible.performer_id if item.responsible else None
        if original_responsible and responsible.findData(original_responsible) < 0:
            responsible.addItem(self._performer_names.get(original_responsible, original_responsible), original_responsible)
        responsible.setCurrentIndex(responsible.findData(original_responsible))
        form.addRow(self._t("Ответственный", "Responsible person"), responsible)
        hours = QDoubleSpinBox()
        hours.setObjectName("workEstimateHours")
        hours.setRange(0, max(1_000_000, item.estimate.effort_hours))
        hours.setSpecialValueText(self._t("Без оценки", "No estimate"))
        hours.setValue(item.estimate.effort_hours)
        form.addRow(self._t("Оценка, ч", "Estimated hours"), hours)
        dates = {}
        for key, label in (
            ("planned_start", self._t("Плановое начало", "Planned start")),
            ("planned_finish", self._t("Плановый срок", "Due date")),
            ("response_due_at", self._t("Назначить до", "Assign by")),
        ):
            stored = getattr(item.estimate, key)
            date = QDateTimeEdit(
                QDateTime.fromMSecsSinceEpoch(int(stored.timestamp() * 1000)) if stored else QDateTime.currentDateTime(),
            )
            date.setCalendarPopup(True)
            enabled = QCheckBox(label)
            enabled.setChecked(stored is not None)
            date.setEnabled(stored is not None)
            enabled.toggled.connect(date.setEnabled)
            form.addRow(enabled, date)
            dates[key] = (enabled, date, stored)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(editor.accept)
        buttons.rejected.connect(editor.reject)
        form.addRow(buttons)
        if editor.exec() == QDialog.DialogCode.Accepted:
            estimate = {"effort_hours": hours.value()}
            for key, (enabled, date, stored) in dates.items():
                stamp = date.dateTime().toMSecsSinceEpoch()
                original = stored if stored is not None and int(stored.timestamp() * 1000) == stamp else None
                estimate[key] = (original or datetime.fromtimestamp(stamp / 1000, UTC)).isoformat() if enabled.isChecked() else None
            arguments = {
                "item_id": item.id,
                "title": title.text().strip(),
                "kind": kind.currentData(),
                "description": description.toPlainText(),
                "estimate": estimate,
            }
            if responsible.currentData() != original_responsible:
                arguments["responsible"] = {"performer_id": responsible.currentData()} if responsible.currentData() else None
            self._mutate("revise_item", arguments)
        editor.deleteLater()

    def _assignment_changed(self):
        self.assign_button.setEnabled(bool(self.selected_item() and self.plan.state not in
            {WorkPlanState.COMPLETED, WorkPlanState.CANCELLED} and self.performer.currentData()))

    def _key(self, operation, arguments):
        signature = json.dumps([self.plan.id if self.plan else None, operation, arguments], sort_keys=True)
        if self._pending_command is None or self._pending_command[0] != signature:
            self._pending_command = (signature, str(uuid4()))
        return self._pending_command[1]

    def _saved(self, plan):
        self._pending_command = None
        self._show_plan(plan)

    def create_plan(self):
        title = self.plan_title.text().strip()
        key = self._key("create", {"title": title})

        def created(plan):
            self.plan_title.clear()
            self._saved(plan)
            self.plan_tabs.setCurrentWidget(self.task_form_page)

        self._run(
            lambda: self.service.create_work_plan(
                project_id=self.project_id,
                title=title,
                principal=self.principal,
                idempotency_key=key,
            ),
            created,
        )

    def delete_plan(self):
        if self.plan is None:
            return
        if QMessageBox.question(
            self, self._t("Удалить план", "Delete plan"),
            self._t("Удалить план из списка? История изменений будет сохранена.",
                    "Remove this plan from the list? Its history will be retained."),
        ) != QMessageBox.StandardButton.Yes:
            return

        def deleted(plan):
            self._pending_command = None
            self.plans.blockSignals(True)
            index = next((i for i in range(self.plans.count()) if self.plans.itemData(i).id == plan.id), -1)
            if index >= 0:
                self.plans.removeItem(index)
            self.plans.blockSignals(False)
            self._show_plan(self.plans.currentData())

        self._mutate("delete", {}, on_saved=deleted)

    def _mutate(self, operation, arguments, *, on_saved=None):
        if self.plan is None:
            return
        plan_id, revision = self.plan.id, self.plan.revision
        key = self._key(operation, arguments)
        self._run(
            lambda: self.service.mutate_work_plan(
                project_id=self.project_id,
                plan_id=plan_id,
                principal=self.principal,
                expected_revision=revision,
                operation=operation,
                arguments=arguments,
                idempotency_key=key,
            ),
            on_saved or self._saved,
        )

    def clear_evidence(self):
        self._evidence_versions = {}
        self.evidence.clear()
        self.evidence.setToolTip("")
        self.clear_evidence_button.setEnabled(False)

    def _criterion_selected(self):
        item = self.selected_item()
        criterion_id = self.criteria.currentData()
        context = (item.id if item else None, criterion_id, item.scope if item else None)
        if context != self._evidence_context:
            self._evidence_context = context
            self.clear_evidence()
            criterion = next((c for c in item.criteria if c.id == criterion_id), None) if item else None
            if criterion:
                self._evidence_versions = {str(identifier): self._t("Сохранённая версия", "Recorded version") for identifier in criterion.evidence_version_ids}
            self._show_evidence_summary()

    def _show_evidence_summary(self):
        self.evidence.setText(self._t("Выбрано версий: ", "Selected versions: ") + str(len(self._evidence_versions)) if self._evidence_versions else "")
        self.evidence.setToolTip("\n".join(self._evidence_versions.values()))
        self.clear_evidence_button.setEnabled(bool(self._evidence_versions))

    def choose_evidence(self):
        from kraken_hub.presentation.qt.planning_evidence_picker import PlanningEvidencePicker
        item = self.selected_item()
        if item is None or self._project is None:
            return
        picker = PlanningEvidencePicker(self.service, self.project_id, self._project, self._available_layers,
            item.scope, self._evidence_versions, self, language=self.language, background_workers=self._background_workers)
        self._evidence_picker = picker
        try:
            if picker.exec() == QDialog.DialogCode.Accepted:
                self._evidence_versions = picker.selected_versions
                self._show_evidence_summary()
        finally:
            self._evidence_picker = None
            picker.deleteLater()

    def add_item(self):
        if self.plan is None:
            return
        layers = self._selected_layers()
        scope = {"layer_ids": layers}
        description = self.criterion_description.text().strip()
        viewing_only = len(layers) == 1 and self.viewing_only.isChecked() and self.item_type.currentData() == "task"
        if viewing_only and not description:
            description = self._t("Просмотр слоя подтверждён", "Layer viewing confirmed")
        if self._matrix_scope is not None:
            layer_id, coordinates = self._matrix_scope
            if layers != [layer_id] or not coordinates or not description:
                self.status.setText(self._t(
                    "Для задачи из матрицы нужны доступный слой, кадры и критерий приёмки.",
                    "A matrix task needs an available layer, selected frames, and an acceptance criterion.",
                ))
                return
            scope["frame_coordinates"] = coordinates
        item = {
            "title": self.item_title.text().strip(),
            "scope": scope,
            "kind": self.item_type.currentData(),
            "description": self.item_description.toPlainText(),
        }
        if self.performer.currentData():
            item["assignment"] = {"performer_id": self.performer.currentData()}
        if self.responsible.currentData():
            item["responsible"] = {"performer_id": self.responsible.currentData()}
        if description:
            item["criteria"] = [{"description": description, "required": True}]
            if viewing_only:
                item["criteria"][0]["requires_evidence"] = False
        existing_ids = {work.id for work in self.plan.items}

        def added(plan):
            self._saved(plan)
            self.plan_tabs.setCurrentWidget(self.tasks_page)
            for work in plan.items:
                if work.id not in existing_ids:
                    self._select_work_item(work.id)
                    break
            if self._matrix_scope is not None:
                self._matrix_scope = None
                self.matrix_scope_hint.hide()
                self.viewing_only.setChecked(False)
                self.layer_ids.setEnabled(True)
                self.item_title.clear()
                self.item_description.clear()
                self.criterion_description.clear()

        self._mutate("add_item", {"item": item}, on_saved=added)

    def assign(self):
        item = self.selected_item()
        if item and self.performer.currentData():
            self._mutate("assign", {"item_id": item.id, "assignment": {"performer_id": self.performer.currentData()}})

    def transition(self, state):
        self._mutate("transition", {"state": state})

    def capture_baseline(self):
        self._mutate("capture_baseline", {})

    def move_item(self):
        item = self.selected_item()
        if item and self.target_state.currentData():
            arguments = {"item_id": item.id, "state": self.target_state.currentData()}
            reason = self.reason.text().strip()
            if reason:
                arguments["reason"] = reason

            def moved(plan):
                self.reason.clear()
                self._saved(plan)

            self._mutate("move_item", arguments, on_saved=moved)

    def record_progress(self):
        item = self.selected_item()
        if item:
            self._mutate(
                "record_progress",
                {
                    "item_id": item.id,
                    "fraction": self.percent.value() / 100,
                    "actual_effort_hours": self.effort.value(),
                },
            )

    def satisfy_criterion(self):
        item = self.selected_item()
        if item and self.criteria.currentData():
            self._mutate(
                "satisfy_criterion",
                {
                    "item_id": item.id,
                    "criterion_id": self.criteria.currentData(),
                    "evidence_version_ids": list(self._evidence_versions),
                },
            )

    def _show_templates(self, templates):
        selected = self.templates.currentData()
        selected_id = selected.id if selected else None
        self.templates.clear()
        for template in templates:
            self.templates.addItem(f"{template.title} (v{template.version})", template)
        index = next((i for i in range(self.templates.count()) if self.templates.itemData(i).id == selected_id), 0)
        self.templates.setCurrentIndex(index if self.templates.count() else -1)
        self.edit_template_button.setEnabled(bool(templates))
        self.apply_template_button.setEnabled(
            bool(templates and self.plan and self.plan.state in {WorkPlanState.DRAFT, WorkPlanState.ACTIVE})
        )

    def edit_template(self, existing):
        from kraken_hub.presentation.qt.work_template_editor import WorkTemplateEditor

        template = self.templates.currentData() if existing else None
        if existing and template is None:
            return
        editor = WorkTemplateEditor(self, template=template, language=self.language)
        if editor.exec() != QDialog.DialogCode.Accepted:
            return
        definition = editor.definition
        identity = {
            "template_id": template.id if template else None,
            "expected_version": template.version if template else 0,
            "definition": definition,
        }
        key = self._key("save_template", identity)

        def saved(result):
            self._pending_command = None
            templates = [self.templates.itemData(i) for i in range(self.templates.count())]
            self._show_templates([t for t in templates if t.id != result.id] + [result])
            self.templates.setCurrentIndex(
                next(i for i in range(self.templates.count()) if self.templates.itemData(i).id == result.id)
            )

        self._run(
            lambda: self.service.save_work_template(
                project_id=self.project_id,
                principal=self.principal,
                idempotency_key=key,
                **identity,
            ),
            saved,
        )

    def apply_template(self):
        template = self.templates.currentData()
        if template is None or self.plan is None:
            return
        try:
            coordinates = []
            for pair in self.template_frames.text().split(";"):
                if pair.strip():
                    values = [int(value.strip()) for value in pair.split(",")]
                    if len(values) != 2:
                        raise ValueError(self._t("Укажите координаты X,Y", "Enter X,Y coordinates"))
                    coordinates.append(values)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        scope = {"layer_ids": self._selected_layers()}
        if coordinates:
            scope["frame_coordinates"] = coordinates
        assignments = {}
        if self.performer.currentData():
            assignments = {task.key: {"performer_id": self.performer.currentData()} for task in template.tasks}
        self._mutate(
            "apply_template",
            {"template_id": template.id, "version": template.version, "scope": scope, "assignments": assignments},
        )
