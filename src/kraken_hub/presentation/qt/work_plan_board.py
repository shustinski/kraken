"""Project work board, measured analytics and event-level task drill-down."""

from __future__ import annotations

import json
from contextvars import copy_context
from datetime import UTC, datetime
from functools import partial

from PyQt6.QtCore import QDate, QDateTime, Qt, pyqtSignal
from kraken_core.settings import QSettings
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from html import escape
from math import isfinite
from uuid import uuid4

from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread
from kraken_hub.presentation.qt.work_frame_issue import (
    IssuePlannedFrames, issuable_frame_scope, issue_participant_text, issue_recipients, issued_frame_participants, update_issue_button,
)
from kraken_hub.presentation.qt.work_kind_labels import work_kind_label
from kraken_hub.presentation.qt.work_plan_calendar import WorkPlanCalendarWidget
from kraken_manager.application.errors import NotFoundError
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.reports import ReportService
from kraken_manager.infrastructure.reports.work_plans import WORK_PLAN_METRICS

STATES = ("planned", "running", "blocked", "in_review", "accepted", "cancelled")


class WorkPlanBoardWidget(QWidget):
    workItemActivated = pyqtSignal(str, str)
    workPlansRequested = pyqtSignal(str)
    framesIssued = pyqtSignal()

    def __init__(
        self,
        service,
        principal,
        project_id=None,
        parent=None,
        *,
        language="Русский",
        background_workers=None,
        settings=None,
        refresh_on_init: bool = True,
        issue_planned_frames: IssuePlannedFrames | None = None,
        open_work_frames=None,
    ):
        super().__init__(parent)
        self.service, self.principal = service, principal
        self._issue_planned_frames = issue_planned_frames
        self._open_work_frames = open_work_frames
        self._issue_recipients = frozenset()
        self._issued_participants = {}
        self.language, self._fixed_project = language, str(project_id) if project_id else None
        self._background_workers, self._worker = background_workers, None
        self._settings = settings or QSettings("Kraken", "KrakenHub")
        self._state_key = f"planning/board/{self._fixed_project or 'catalog'}/{principal.id}"
        self._views_key = self._state_key + "/views"
        try:
            restored = json.loads(str(self._settings.value(self._state_key, "{}")))
            self._initial_filters = restored if isinstance(restored, dict) else {}
        except (ValueError, TypeError):
            self._initial_filters = {}
        self._loaded_catalogs = set()
        self._refresh_pending = False
        self.report = None
        self._end_follows_now = True
        self._has_plans = False
        self._capacities = {}
        self._drilldown = None
        self._matching_rows = []
        self._performer_names, self._layer_names = {}, {}
        root = QVBoxLayout(self)
        self.controls = QWidget()
        layout = QVBoxLayout(self.controls)
        root.addWidget(self.controls)
        row = QHBoxLayout()
        self.project = QComboBox()
        self.project.setObjectName("workBoardProject")
        self.project.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.plans = QComboBox()
        self.plans.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for combo in (self.project, self.plans):
            combo.setMaximumWidth(250)
        self.layers = QComboBox()
        self.performers = QComboBox()
        self.states = QComboBox()
        for combo, ru, en in (
            (self.project, "Проект", "Project"),
            (self.plans, "План", "Plan"),
        ):
            row.addWidget(QLabel(self._t(ru, en)))
            row.addWidget(combo)
        self.plans.addItem(self._t("Все планы", "All plans"), None)
        self.layers.addItem(self._t("Все слои", "All layers"), None)
        self.performers.addItem(self._t("Все исполнители", "All performers"), None)
        self.states.addItem(self._t("Все состояния", "All states"), None)
        for state in STATES:
            self.states.addItem(self._state(state), state)
        self.filters_button = QToolButton()
        self.filters_button.setText(self._t("Фильтры", "Filters"))
        self.filters_button.setCheckable(True)
        row.addWidget(self.filters_button)
        self.live_snapshot = QCheckBox(self._t("Сейчас", "Now"))
        self.live_snapshot.setChecked(True)
        row.addWidget(self.live_snapshot)
        self.refresh_button = QPushButton(self._t("Обновить", "Refresh"))
        self.refresh_button.clicked.connect(self.refresh)
        row.addWidget(self.refresh_button)
        export_button = QPushButton(self._t("Экспорт", "Export"))
        export_button.setObjectName("workBoardExport")
        export_menu = QMenu(export_button)
        export_button.setMenu(export_menu)
        csv_action = export_menu.addAction("CSV")
        xlsx_action = export_menu.addAction("XLSX")
        csv_action.triggered.connect(lambda: self.export("csv"))
        xlsx_action.triggered.connect(lambda: self.export("xlsx"))
        row.addWidget(export_button)
        self.open_view = QPushButton(self._t("Открыть вид…", "Open view…"))
        self.open_view.clicked.connect(self._open_named_view)
        row.addWidget(self.open_view)
        self.save_view = QPushButton(self._t("Сохранить вид…", "Save view…"))
        self.save_view.clicked.connect(self._save_named_view)
        row.addWidget(self.save_view)
        self.shared_views = QPushButton(self._t("Общие виды", "Shared views"))
        self.shared_views.hide()
        shared_menu = QMenu(self.shared_views)
        self.shared_views.setMenu(shared_menu)
        for mode, label in (
            ("open", self._t("Открыть общий вид…", "Open shared view…")),
            ("save", self._t("Сохранить общий вид…", "Save shared view…")),
            ("delete", self._t("Удалить общий вид…", "Delete shared view…")),
        ):
            shared_menu.addAction(label).triggered.connect(lambda _, operation=mode: self._shared_view(operation))
        row.addWidget(self.shared_views)
        row.addStretch()
        layout.addLayout(row)
        self.filters = QWidget()
        filters_layout = QVBoxLayout(self.filters)
        filters_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.filters)
        row = QHBoxLayout()
        for combo, ru, en in (
            (self.layers, "Слой", "Layer"),
            (self.performers, "Исполнитель", "Performer"),
            (self.states, "Состояние", "State"),
        ):
            row.addWidget(QLabel(self._t(ru, en)))
            row.addWidget(combo)
        self.include_archive = QCheckBox(self._t("Показывать архив", "Show archive"))
        self.include_archive.toggled.connect(self._render_board)
        row.addWidget(self.include_archive)
        filters_layout.addLayout(row)
        self.filters.hide()
        self.filters_button.toggled.connect(self.filters.setVisible)
        self.live_snapshot.toggled.connect(lambda live: self.filters_button.setChecked(not live))
        row = QHBoxLayout()
        self.start = QDateTimeEdit(QDateTime.currentDateTime().addDays(-30))
        self.end = QDateTimeEdit(QDateTime.currentDateTime())
        self.as_of = QDateTimeEdit(QDateTime.currentDateTime())
        for widget, ru, en in (
            (self.start, "Период с", "Period from"),
            (self.end, "До", "To"),
            (self.as_of, "Состояние на дату", "As of"),
        ):
            widget.setDisplayFormat("dd.MM.yyyy HH:mm")
            widget.setCalendarPopup(True)
            row.addWidget(QLabel(self._t(ru, en)))
            row.addWidget(widget)
        self.as_of.setEnabled(False)
        self.live_snapshot.toggled.connect(lambda live: self.as_of.setEnabled(not live))
        self.end.dateTimeChanged.connect(lambda: setattr(self, "_end_follows_now", False))
        self.as_of.dateTimeChanged.connect(lambda: self.live_snapshot.setChecked(False))
        filters_layout.addLayout(row)
        row = QHBoxLayout()
        workload_page = QWidget()
        workload_layout = QVBoxLayout(workload_page)
        self.capacity_performer = QComboBox()
        self.capacity = QDoubleSpinBox()
        self.capacity.setRange(0, 24)
        self.capacity.setDecimals(2)
        self.capacity.setSpecialValueText(self._t("Не задана", "Unknown"))
        self.set_capacity = QPushButton(self._t("Сохранить часы", "Save hours"))
        self.set_capacity.clicked.connect(self._set_capacity)
        self.preview_capacity = QPushButton(self._t("Оценить сценарий", "Preview scenario"))
        self.preview_capacity.clicked.connect(self._preview_capacity)
        row.addWidget(QLabel(self._t("Доступно часов в день", "Available hours per day")))
        row.addWidget(self.capacity_performer)
        row.addWidget(self.capacity)
        row.addWidget(self.set_capacity)
        row.addWidget(self.preview_capacity)
        workload_layout.addLayout(row)
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            self._t("Поиск по номеру или содержимому карточки", "Search number or card content")
        )
        self.search.textChanged.connect(self._render_board)
        filters_layout.addWidget(self.search)
        self.metric_drilldown_button = QPushButton(
            self._t("Показать работы выбранного показателя", "Show work behind selected metric")
        )
        self.metric_drilldown_button.setEnabled(False)
        self.metric_drilldown_button.clicked.connect(lambda: self._metric_selected(self.metrics.currentRow(), 0))
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter = splitter
        splitter.setChildrenCollapsible(False)
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)
        board = QWidget()
        board_layout = QVBoxLayout(board)
        board_columns = QWidget()
        self.board_columns = board_columns
        columns_layout = QHBoxLayout(board_columns)
        columns_layout.setContentsMargins(0, 0, 0, 0)
        board_layout.addWidget(board_columns, 1)
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_message = QLabel()
        self.empty_message.setObjectName("emptyState")
        self.empty_message.setWordWrap(True)
        self.empty_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty_message)
        self.empty_hint = QLabel()
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty_hint)
        self.empty_action = QPushButton()
        self.empty_action.clicked.connect(self._empty_action)
        empty_layout.addWidget(self.empty_action, 0, Qt.AlignmentFlag.AlignHCenter)
        board_layout.addWidget(empty, 1)
        self.empty = empty
        self.empty.hide()
        self.board_columns.hide()
        self._column_labels = {}
        self.columns = {}
        self._column_widgets = {}
        for state in ("planned", "issued", *STATES[1:]):
            column = QWidget()
            column_layout = QVBoxLayout(column)
            label = QLabel(self._state(state))
            self._column_labels[state] = label
            column_layout.addWidget(label)
            cards = QListWidget()
            cards.setObjectName(f"workBoard_{state}")
            cards.itemClicked.connect(self.show_task)
            cards.itemActivated.connect(self.show_task)
            cards.itemDoubleClicked.connect(self._open_task)
            cards.setWordWrap(True)
            cards.setMinimumWidth(0)
            column_layout.addWidget(cards)
            columns_layout.addWidget(column, 1)
            self.columns[state] = cards
            self._column_widgets[state] = column
        self.tabs.addTab(board, self._t("Доска работ", "Work board"))
        self.hierarchy = QTreeWidget()
        self.hierarchy.setHeaderLabels(
            [
                self._t("Этап / работа", "Stage / work"),
                self._t("Состояние", "State"),
                self._t("Плановое окончание", "Planned finish"),
            ]
        )
        self.hierarchy.itemClicked.connect(lambda item, column: self._show_row(item.data(0, Qt.ItemDataRole.UserRole)))
        self.hierarchy.itemDoubleClicked.connect(
            lambda item, column: self._activate(item.data(0, Qt.ItemDataRole.UserRole))
        )
        plan_views = QTabWidget()
        plan_views.addTab(self.hierarchy, self._t("Иерархия", "Hierarchy"))
        self.tabs.addTab(plan_views, self._t("План работ", "Work plan"))
        self.metrics = self._table(
            [self._t("Показатель", "Metric"), self._t("Значение", "Value"), self._t("Единицы", "Unit")]
        )
        self.metrics.cellDoubleClicked.connect(self._metric_selected)
        self.metrics.itemSelectionChanged.connect(
            lambda: self.metric_drilldown_button.setEnabled(self.metrics.currentRow() >= 0)
        )
        metrics_page = QWidget()
        metrics_layout = QVBoxLayout(metrics_page)
        metrics_layout.addWidget(self.metrics)
        metrics_layout.addWidget(self.metric_drilldown_button, 0, Qt.AlignmentFlag.AlignLeft)
        reports = QTabWidget()
        reports.addTab(metrics_page, self._t("Показатели плана", "Plan metrics"))
        self.workload = self._table(
            [
                self._t("Исполнитель", "Performer"),
                self._t("Открыто работ", "Open work"),
                self._t("Зарегистрировано, ч", "Reported hours"),
                self._t("Осталось по оценке, ч", "Estimated hours left"),
                self._t("Часов/календарный день", "Hours/calendar day"),
            ]
        )
        self.workload.cellDoubleClicked.connect(self._workload_selected)
        workload_layout.addWidget(self.workload)
        self.tabs.addTab(workload_page, self._t("Загрузка исполнителей", "Performer workload"))
        self.baselines = self._table(
            [
                self._t("Работа", "Work"),
                self._t("Изменение объёма", "Scope change"),
                self._t("Разница оценки, ч", "Estimate delta, h"),
                self._t("Сдвиг плана, ч", "Plan shift, h"),
                self._t("Отклонение приёмки, ч", "Acceptance variance, h"),
            ]
        )
        self.baselines.cellDoubleClicked.connect(self._baseline_selected)
        plan_views.addTab(self.baselines, self._t("Сравнение с сохранённым планом", "Baseline comparison"))
        self.compute = self._table(
            [
                self._t("Слой", "Layer"),
                self._t("Активные операции", "Active operations"),
                self._t("Резерв CPU / ёмкость", "CPU reserved / capacity"),
                self._t("Резерв GPU / ёмкость", "GPU reserved / capacity"),
                self._t("Резерв памяти МБ / ёмкость", "Memory MB reserved / capacity"),
                self._t("Измеренная загрузка", "Measured utilization"),
            ]
        )
        reports.addTab(self.compute, self._t("Резервы вычислений", "Compute reservations"))
        self.host_resources = QTextBrowser()
        reports.addTab(self.host_resources, self._t("Ресурсы сейчас", "Current host resources"))
        self.tabs.addTab(reports, self._t("Аналитика", "Analytics"))
        self.list_view = QWidget()
        list_layout = QVBoxLayout(self.list_view)
        self.work_list = self._table([
            self._t("Номер", "Number"), self._t("Задача", "Work"), self._t("Тип", "Type"),
            self._t("Состояние", "State"), self._t("Исполнитель", "Performer"), self._t("Срок", "Due"),
        ])
        self.work_list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.work_list.cellClicked.connect(lambda row, _column: self._show_row(self._listed_work(row)))
        self.work_list.cellDoubleClicked.connect(lambda row, _column: self._activate(self._listed_work(row)))
        list_layout.addWidget(self.work_list)
        list_actions = QHBoxLayout()
        self.open_list_item = QPushButton(self._t("Открыть выбранную задачу", "Open selected work"))
        self.open_list_item.setEnabled(False)
        self.open_list_item.clicked.connect(lambda: self._activate(self._listed_work(self.work_list.currentRow())))
        self.work_list.itemSelectionChanged.connect(
            lambda: self.open_list_item.setEnabled(bool(self.work_list.selectedItems()))
        )
        list_actions.addWidget(self.open_list_item)
        list_actions.addStretch()
        list_actions.addWidget(QLabel(self._t("Страница", "Page")))
        self.list_page = QSpinBox()
        self.list_page.setRange(1, 1)
        self.list_page.valueChanged.connect(self._render_list)
        list_actions.addWidget(self.list_page)
        self.list_count = QLabel()
        list_actions.addWidget(self.list_count)
        list_layout.addLayout(list_actions)
        self.tabs.addTab(self.list_view, self._t("Список", "List"))
        self.work_calendar = WorkPlanCalendarWidget(language=self.language)
        self.work_calendar.taskActivated.connect(self._activate)
        self.tabs.addTab(self.work_calendar, self._t("Календарь", "Calendar"))
        details = QWidget()
        self.detail_panel = details
        details.setMinimumWidth(320)
        details_layout = QVBoxLayout(details)
        detail_header = QHBoxLayout()
        detail_header.addWidget(QLabel(self._t("Карточка работы", "Work details")), 1)
        self.close_details = QPushButton("×")
        self.close_details.setAccessibleName(self._t("Закрыть карточку", "Close details"))
        self.close_details.clicked.connect(self._close_details)
        detail_header.addWidget(self.close_details)
        details_layout.addLayout(detail_header)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(False)
        self.detail_tabs = QTabWidget()
        self.detail_tabs.addTab(self.details, self._t("Подробности", "Details"))
        details_layout.addWidget(self.detail_tabs, 1)
        self.changes = self._table(
            [
                self._t("Время", "Time"),
                self._t("Состояние", "State"),
                self._t("Кто", "Who"),
            ]
        )
        self.changes.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.changes.verticalHeader().hide()
        self.detail_tabs.addTab(self.changes, self._t("История", "History"))
        self.open_button = QPushButton(self._t("Открыть работу", "Open work"))
        self.open_button.clicked.connect(lambda: self._activate(self._selected_task))
        detail_actions = QHBoxLayout()
        detail_actions.addWidget(self.open_button)
        self.copy_link_button = QPushButton(self._t("Копировать ссылку", "Copy work link"))
        self.copy_link_button.clicked.connect(self._copy_link)
        detail_actions.addWidget(self.copy_link_button)
        details_layout.addLayout(detail_actions)
        self.issue_button = QPushButton(self._t("Выдать работу…", "Issue work…"))
        self.issue_button.clicked.connect(self._issue_selected)
        self.issue_button.setVisible(issue_planned_frames is not None)
        self.issue_button.setEnabled(False)
        details_layout.addWidget(self.issue_button)
        self.view_frames = QPushButton(self._t("Открыть кадры", "Open frames"))
        self.view_frames.clicked.connect(self._view_selected_frames)
        details_layout.addWidget(self.view_frames)
        self.confirm_view = QPushButton(self._t("Подтвердить просмотр", "Confirm viewed"))
        self.confirm_view.clicked.connect(lambda: self._change_selected_task("confirm_viewed"))
        details_layout.addWidget(self.confirm_view)
        self.cancel_task = QPushButton(self._t("Отменить задачу", "Cancel task"))
        self.cancel_task.clicked.connect(lambda: self._change_selected_task("move_item"))
        details_layout.addWidget(self.cancel_task)
        self._viewed_reference = None
        self.live_snapshot.toggled.connect(self._close_details)
        for button in (
            self.filters_button, self.refresh_button, export_button, self.open_view, self.save_view,
            self.shared_views, self.close_details, self.copy_link_button,
        ):
            button.setProperty("boardSecondary", True)
        self._selected_task = None
        splitter.addWidget(details)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        self.detail_panel.hide()
        self._detail_width_initialized = False
        layout.addWidget(splitter, 1)
        self.forecast = QLabel()
        self.forecast.setWordWrap(True)
        workload_layout.addWidget(self.forecast)
        self.scenario = QLabel()
        self.scenario.setWordWrap(True)
        self.scenario.setTextFormat(Qt.TextFormat.PlainText)
        self.scenario.hide()
        workload_layout.addWidget(self.scenario)
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.clear_drilldown = QPushButton(self._t("Показать все карточки", "Show all cards"))
        self.clear_drilldown.clicked.connect(self._clear_drilldown)
        board_layout.insertWidget(0, self.clear_drilldown, 0, Qt.AlignmentFlag.AlignLeft)
        self.clear_drilldown.hide()
        self.states.setCurrentIndex(max(0, self.states.findData(self._initial_filters.get("states"))))
        self.search.setText(str(self._initial_filters.get("search", "")))
        saved_tab = self._initial_filters.get("view")
        tab_keys = ("board", "plan", "workload", "analytics", "list", "calendar")
        self._tab_keys = tab_keys
        self._restore_period(self._initial_filters)
        self.include_archive.setChecked(self._initial_filters.get("include_archive") is True)
        saved_tab = tab_keys.index(saved_tab) if saved_tab in tab_keys else 0
        self.tabs.setCurrentIndex(saved_tab if isinstance(saved_tab, int) and 0 <= saved_tab < self.tabs.count() else 0)
        self.tabs.currentChanged.connect(self._save_preferences)
        self.tabs.currentChanged.connect(self._render_list)
        self.tabs.currentChanged.connect(self._render_calendar)
        for combo in (self.plans, self.layers, self.performers, self.states):
            combo.currentIndexChanged.connect(self.refresh)
        self.project.currentIndexChanged.connect(self._project_changed)
        self.capacity_performer.currentIndexChanged.connect(self._capacity_selected)
        if self._fixed_project:
            try:
                self._capacities = self._capacity_preferences()
            except (ValueError, TypeError):
                self._capacities = {}
        self.filters_button.toggled.connect(self._ensure_catalogs)
        self.tabs.currentChanged.connect(self._ensure_catalogs)
        if refresh_on_init:
            self.refresh()

    def _t(self, ru, en):
        return en if self.language == "English" else ru

    def _state(self, value):
        ru = {
            "planned": "Запланировано",
            "issued": "Выдано",
            "running": "В работе",
            "blocked": "Заблокировано",
            "in_review": "На приёмке",
            "accepted": "Принято",
            "cancelled": "Отменено",
        }
        return self._t(ru.get(value, value), value.replace("_", " "))

    @staticmethod
    def _table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _format(self, value):
        if value is None:
            return self._t("Нет данных", "Unknown")
        return f"{value:.3g}" if isinstance(value, float) else str(value)

    @staticmethod
    def _local_time(value):
        return datetime.fromisoformat(value).astimezone().strftime("%d.%m.%Y %H:%M")

    def _close_details(self):
        self._selected_task = None
        self.issue_button.setEnabled(False)
        self.detail_panel.hide()
        for column in self.columns.values():
            column.clearSelection()

    def _empty_action(self):
        if not self._has_plans:
            project_id = self.project.currentData()
            if project_id:
                self.workPlansRequested.emit(project_id)
            return
        self._drilldown = None
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        for combo in (self.plans, self.layers, self.performers, self.states):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.refresh()

    def _request(self):
        as_of = (
            datetime.now(UTC)
            if self.live_snapshot.isChecked()
            else datetime.fromtimestamp(self.as_of.dateTime().toMSecsSinceEpoch() / 1000, UTC)
        )
        request = {
            "as_of": as_of,
            "start": datetime.fromtimestamp(self.start.dateTime().toSecsSinceEpoch(), UTC),
            "end": as_of
            if self._end_follows_now
            else datetime.fromtimestamp(self.end.dateTime().toMSecsSinceEpoch() / 1000, UTC),
            "capacity_by_performer": dict(self._capacities),
        }
        for combo, key in (
            (self.plans, "plan_ids"),
            (self.layers, "layer_ids"),
            (self.performers, "performer_ids"),
            (self.states, "states"),
        ):
            selected = combo.currentData() or self._initial_filters.get(key)
            if selected:
                request[key] = [selected]
        return request

    def _run(self, call, callback, *, disable_controls=True, after_success=None):
        if self._worker is not None:
            return
        if disable_controls:
            self.controls.setEnabled(False)
        worker = _BackgroundCallThread(partial(copy_context().run, call), parent=self)
        self._worker = worker
        if self._background_workers is not None:
            self._background_workers.add(worker)
        completed = False

        def succeeded(value):
            nonlocal completed
            try:
                callback(value)
                completed = True
            except Exception as exc:
                self.status.setText(str(exc))

        worker.succeeded.connect(succeeded)
        worker.failed.connect(lambda message: self.status.setText(self._t("Ошибка: ", "Error: ") + message))

        def finished():
            if self._background_workers is not None:
                self._background_workers.discard(worker)
            self._worker = None
            self.controls.setEnabled(True)
            if self._refresh_pending:
                self._refresh_pending = False
                self.refresh()
            elif completed and after_success is not None:
                after_success()

        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _needed_catalogs(self):
        if self.filters_button.isChecked():
            return {"performers", "layers"}
        return {"performers"} if self.tabs.currentIndex() == 2 else set()

    def _read_catalogs(self, project, needed):
        catalogs = {}
        if "performers" in needed:
            reader = getattr(self.service, "list_project_performers", None)
            people = (
                self.service.list_performers(include_archived=True)
                if reader is None
                else reader(project, include_archived=True)
            )
            catalogs["performers"] = {str(p.id): p.name for p in people}
        if "layers" in needed:
            catalogs["layers"] = {
                str(layer.id): layer.name for layer in self.service.list_layers(project, include_archived=True)
            }
        return catalogs

    def _fill_catalogs(self, catalogs):
        if "performers" in catalogs:
            self._performer_names = catalogs["performers"]
            options = [(name, identifier) for identifier, name in self._performer_names.items()]
            self._fill(self.performers, options, self._t("Все исполнители", "All performers"))
            self._fill(self.capacity_performer, options)
        if "layers" in catalogs:
            self._layer_names = catalogs["layers"]
            self._fill(
                self.layers,
                [(name, identifier) for identifier, name in self._layer_names.items()],
                self._t("Все слои", "All layers"),
            )

    def _ensure_catalogs(self, *_):
        needed = self._needed_catalogs() - self._loaded_catalogs
        project = self.project.currentData()
        if not needed or not project or self.report is None:
            return
        if self._worker is not None:
            self._worker.finished.connect(self._ensure_catalogs)
            return

        def loaded(catalogs):
            if project != self.project.currentData():
                return
            self._fill_catalogs(catalogs)
            self._loaded_catalogs.update(catalogs)
            self._capacity_selected()

        self._run(lambda: self._read_catalogs(project, needed), loaded, disable_controls=False)

    def refresh(self, *args):
        if self._worker is not None:
            self._refresh_pending = True
            return
        self.status.setText(self._t("Загрузка работ…", "Loading work…"))
        request = self._request()
        project_id = self._fixed_project or self._initial_filters.get("project_id") or self.project.currentData()

        live = self.live_snapshot.isChecked()
        needed = self._needed_catalogs()
        if request.get("layer_ids"):
            needed.add("layers")
        if request.get("performer_ids"):
            needed.add("performers")

        def load():
            if self._fixed_project:
                fixed = self.service.get_project(self._fixed_project)
                projects = () if fixed is None else (fixed,)
            else:
                projects = tuple(self.service.list_projects(include_archived=True))
            known_projects = {str(p.id) for p in projects}
            if self._fixed_project and self._fixed_project not in known_projects:
                raise NotFoundError("The selected project is no longer available")
            chosen = project_id if project_id in known_projects else (str(projects[0].id) if projects else None)
            if not chosen:
                return projects, (), (), None, None, (), {}
            plans = self.service.work_plan_choices(chosen)
            catalogs = self._read_catalogs(chosen, needed)
            for key, identifiers in (
                ("plan_ids", {identifier for identifier, _ in plans}),
                ("performer_ids", catalogs.get("performers", {})),
                ("layer_ids", catalogs.get("layers", {})),
            ):
                if key in request and not set(request[key]) <= set(identifiers):
                    request.pop(key)
            report = self.service.work_plan_analytics(chosen, principal=self.principal, **request)
            # Older servers omit display names in reports.
            missing = {
                kind
                for kind, field in (("layers", "layer_names"), ("performers", "performer_names"))
                if kind not in catalogs and field not in report
            }
            catalogs.update(self._read_catalogs(chosen, missing))
            recipients = ()
            project = next(p for p in projects if str(p.id) == chosen)
            if self._issue_planned_frames and live and project.state == "active" and any(self._issuable_scope(row) for row in report["items"]):
                recipients = issue_recipients(self.service, self.principal, chosen)
            linked = {identifier for row in report["items"] for identifier in row.get("work_order_ids", ())}
            names = catalogs.get("performers", report.get("performer_names", {}))
            participants = issued_frame_participants(self.service, project, linked, names)
            return projects, plans, catalogs, chosen, report, recipients, participants

        self._run(load, self._loaded)

    @staticmethod
    def _fill(combo, choices, first=None):
        selected = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        if first is not None:
            combo.addItem(first, None)
        for label, value in choices:
            combo.addItem(label, value)
        found = combo.findData(selected)
        combo.setCurrentIndex(found if found >= 0 else 0)
        combo.blockSignals(False)

    def _loaded(self, result):
        projects, plans, catalogs, chosen, report, self._issue_recipients, self._issued_participants = result
        self._fill(self.project, [(p.name, str(p.id)) for p in projects])
        self.project.blockSignals(True)
        self.project.setCurrentIndex(self.project.findData(chosen))
        self.project.blockSignals(False)
        self.project.setEnabled(self._fixed_project is None)
        self.report = report
        supports = getattr(self.service, "supports_shared_work_views", None)
        self.shared_views.setVisible(bool(report and callable(supports) and supports(chosen)))
        self.scenario.hide()
        if report is None:
            self._matching_rows.clear()
            self._render_list()
            self._render_calendar()
            self._close_details()
            self.empty_message.setText(self._t("Нет доступных проектов", "No projects available"))
            self.empty_hint.hide()
            self.empty_action.hide()
            self.empty.show()
            self.board_columns.hide()
            self.status.clear()
            return
        self._has_plans = bool(plans)
        self._close_details()
        self.details.clear()
        self.changes.setRowCount(0)
        for widget, value in ((self.as_of, report["as_of"]), (self.end, report["end"])):
            widget.blockSignals(True)
            widget.setDateTime(QDateTime.fromMSecsSinceEpoch(int(datetime.fromisoformat(value).timestamp() * 1000)))
            widget.blockSignals(False)
        self._loaded_catalogs = set(catalogs)
        self._fill_catalogs({"performers": report.get("performer_names", {}),
                             "layers": report.get("layer_names", {}), **catalogs})
        self._fill(self.plans, [(title, identifier) for identifier, title in plans], self._t("Все планы", "All plans"))
        if self._needed_catalogs() - self._loaded_catalogs:
            self._ensure_catalogs()
        for combo, key in ((self.plans, "plan_ids"), (self.performers, "performer_ids"), (self.layers, "layer_ids")):
            if self._initial_filters.get(key):
                combo.blockSignals(True)
                combo.setCurrentIndex(max(0, combo.findData(self._initial_filters[key])))
                combo.blockSignals(False)
        self._initial_filters = {}
        self._capacity_selected()
        self._render_board()
        self.hierarchy.clear()
        tree_rows = report["items"][:1000]
        tree_items = {}
        for row in tree_rows:
            item = QTreeWidgetItem([row["title"], self._state(row["state"]), self._format(row["planned_finish"])])
            item.setData(0, Qt.ItemDataRole.UserRole, row)
            tree_items[(row["plan_id"], row["item_id"])] = item
        for row in tree_rows:
            item = tree_items[(row["plan_id"], row["item_id"])]
            parent = tree_items.get((row["plan_id"], row["parent_id"]))
            if parent is not None:
                parent.addChild(item)
            else:
                self.hierarchy.addTopLevelItem(item)
        self.hierarchy.setToolTip(
            self._t("Показано работ: ", "Work items shown: ") + f"{len(tree_rows)}/{len(report['items'])}"
        )
        self.tabs.setTabText(
            1,
            self._t("План работ", "Work plan")
            + (f" ({len(tree_rows)}/{len(report['items'])})" if len(tree_rows) < len(report["items"]) else ""),
        )
        self.metrics.setRowCount(len(WORK_PLAN_METRICS))
        for row, (key, ru, en, unit, formula) in enumerate(WORK_PLAN_METRICS):
            for col, value in enumerate((self._t(ru, en), self._format(report["summary"].get(key)), unit)):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setToolTip(formula)
                self.metrics.setItem(row, col, item)
        self.workload.setRowCount(len(report["workload"]))
        for row, item in enumerate(report["workload"]):
            values = (
                self._performer_names.get(item["performer_id"], self._t("Не назначен", "Unassigned")),
                item["open_items"],
                item["reported_effort_hours"],
                item["remaining_estimated_hours"],
                item["capacity_hours_per_calendar_day"],
            )
            for col, value in enumerate(values):
                cell = QTableWidgetItem(self._format(value))
                cell.setData(Qt.ItemDataRole.UserRole, item["performer_id"])
                self.workload.setItem(row, col, cell)
        self.baselines.setRowCount(len(report["baseline_variance"]))
        for row, item in enumerate(report["baseline_variance"]):
            for col, value in enumerate(
                (
                    item["title"],
                    item["scope_change"],
                    item["planned_effort_delta_hours"],
                    item["planned_finish_delta_hours"],
                    item["acceptance_finish_variance_hours"],
                )
            ):
                cell = QTableWidgetItem(self._format(value))
                cell.setData(Qt.ItemDataRole.UserRole, (item["plan_id"], item["item_id"]))
                self.baselines.setItem(row, col, cell)
        forecast = report["forecast"]
        import json
        resources = report.get("current_compute_resources", {"admission": {"state": "unknown"}})
        self.host_resources.setPlainText(
            self._t(
                "Текущие наблюдения всего узла, включая сторонние процессы. Это не история и не учёт по задачам. "
                "unenforced означает, что глобальный бюджет не включён. null означает неизвестное значение.\n\n",
                "Current whole-host observations include unrelated processes; these are not historical or per-job accounting. "
                "unenforced means the global budget is disabled. null means unknown.\n\n",
            ) + json.dumps(resources, ensure_ascii=False, indent=2)
        )
        self.compute.setRowCount(len(report.get("compute_workload", ())))
        for row, item in enumerate(report.get("compute_workload", ())):
            values = (
                self._layer_names.get(item["layer_id"], item["layer_id"]),
                item["active_operations"],
                *(f"{item['reserved'][key]}/{item['declared_capacity'][key]}" for key in ("cpu", "gpu", "memory_mb")),
                self._format(item["measured_utilization"]),
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                cell.setToolTip(
                    self._t(
                        "Объявленные резервы процесса, а не измеренная загрузка оборудования.",
                        "Declared workflow reservations, not measured hardware utilization.",
                    )
                )
                self.compute.setItem(row, column, cell)
        reasons = {
            "no_remaining_execution": ("нет оставшихся работ", "no remaining work"),
            "blocked_work": ("есть заблокированные работы", "some work is blocked"),
            "missing_estimate": ("не для всех работ задана оценка", "some work has no estimate"),
            "unassigned_work": ("не у всех работ есть исполнитель", "some work is unassigned"),
            "missing_capacity": ("не указаны доступные часы исполнителя", "performer hours are missing"),
            "dependency_outside_forecast": ("зависимость вне расчёта", "a dependency is outside the forecast"),
            "unresolved_dependencies": ("не удалось учесть зависимости", "dependencies could not be resolved"),
            "forecast_outside_calendar_range": ("срок за пределами календаря", "finish is outside the calendar range"),
        }
        finish = forecast["execution_finish_at"]
        reason = reasons.get(forecast["reason"])
        self.forecast.setVisible(bool(report["items"]))
        self.forecast.setText(
            self._t("Оценка завершения работ: ", "Estimated finish: ")
            + (self._local_time(finish) if finish else self._t("Нет данных", "Unknown"))
            + (f" — {self._t(*reason)}" if not finish and reason else "")
        )
        self.forecast.setToolTip("\n".join(forecast.get("assumptions", ())))
        self.status.setText(self._t("Состояние на ", "As of ") + self._local_time(report["as_of"]))
        self._save_preferences()

    def _render_board(self, *args):
        if self.report is None:
            return
        search = self.search.text().strip().casefold()
        for column in self.columns.values():
            column.clear()
        counts = dict.fromkeys(self.columns, 0)
        self._matching_rows = []
        for row in self.report["items"]:
            key = (row["plan_id"], row["item_id"])
            if row.get("archived") and not self.include_archive.isChecked() and self._drilldown is None:
                continue
            if self._drilldown is not None and key not in self._drilldown:
                continue
            if (
                search
                and search
                not in (
                    " ".join((self._reference(row).short_label, row["title"], row["blocking_reason"] or "",
                              " / ".join(row["hierarchy"]), row.get("description", "")))
                ).casefold()
            ):
                continue
            column = "issued" if row["state"] == "planned" and row.get("work_order_ids") else row["state"]
            counts[column] += 1
            self._matching_rows.append(row)
            if self.columns[column].count() >= 250:
                continue
            text = row["title"]
            if row.get("work_order_ids") and column != "issued":
                text += "\n" + self._t("Кадры выданы", "Frames issued")
            performer = self._performer_names.get(row["performer_id"])
            if performer:
                text += "\n" + performer
            if row["planned_finish"]:
                text += "\n" + self._local_time(row["planned_finish"])
            if row["blocking_reason"]:
                text += "\n" + row["blocking_reason"]
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, row)
            self.columns[column].addItem(item)
        if self._selected_task and self._selected_task not in self._matching_rows:
            self._close_details()
        self.list_page.blockSignals(True)
        self.list_page.setRange(1, max(1, (len(self._matching_rows) + 199) // 200))
        self.list_page.setValue(1)
        self.list_page.blockSignals(False)
        self._render_list()
        self._render_calendar()
        for state, count in counts.items():
            self._column_widgets[state].setVisible(state != "cancelled" or self.states.currentData() == "cancelled")
            shown = min(count, 250)
            self._column_labels[state].setText(
                self._state(state) + f" ({shown}/{count})" if shown < count else self._state(state) + f" ({count})"
            )
            self.columns[state].setToolTip(
                self._t("Показано ", "Showing ")
                + f"{min(count, 250)}/{count}"
                + self._t(". Уточните фильтры для большого объёма.", ". Refine filters for large scopes.")
            )
        has_cards = any(count for state, count in counts.items() if not self._column_widgets[state].isHidden())
        self.board_columns.setVisible(has_cards)
        self.empty.setVisible(not has_cards)
        self.clear_drilldown.setVisible(self._drilldown is not None and has_cards)
        if not has_cards:
            self._close_details()
            self.empty_hint.setVisible(not self._has_plans)
            if not self._has_plans:
                message = self._t("В проекте пока нет планов работ", "This project has no work plans yet")
                self.empty_hint.setText(
                    self._t(
                        "Создайте план и добавьте работы, чтобы они появились на доске.",
                        "Create a plan and add work to populate the board.",
                    )
                )
                action = self._t("Перейти к планам", "Open work plans")
            elif (
                search
                or self._drilldown is not None
                or any(combo.currentData() for combo in (self.plans, self.layers, self.performers, self.states))
            ):
                message = self._t("По выбранным фильтрам работ нет", "No work matches the selected filters")
                action = self._t("Сбросить фильтры", "Reset filters")
            else:
                message = self._t("На выбранную дату нет работ для доски", "No work to show on this date")
                action = ""
            self.empty_message.setText(message)
            self.empty_action.setText(action)
            self.empty_action.setVisible(bool(action))
        self._save_preferences()

    def _listed_work(self, row):
        cell = self.work_list.item(row, 0)
        return cell.data(Qt.ItemDataRole.UserRole) if cell else None

    def _render_calendar(self):
        if self.tabs.currentWidget() is not self.work_calendar:
            return
        if self.report is None:
            today = QDate.currentDate().toPyDate()
            self.work_calendar.set_rows([], start=today, end=today)
            return
        self.work_calendar.set_rows(
            self._matching_rows,
            start=self.report["start"],
            end=self.report["end"],
            performer_names=self._performer_names,
        )

    def _render_list(self):
        if self.tabs.currentWidget() is not self.list_view:
            return
        first = (self.list_page.value() - 1) * 200
        rows = self._matching_rows[first:first + 200]
        self.work_list.clearContents()
        self.work_list.setRowCount(len(rows))
        self.open_list_item.setEnabled(False)
        self.list_count.setText(f"/ {self.list_page.maximum()} · {len(self._matching_rows)}")
        for index, row in enumerate(rows):
            values = (
                self._reference(row).short_label,
                row["title"],
                work_kind_label(row.get("kind"), self._t),
                self._state(row["state"]),
                self._performer_names.get(row["performer_id"], ""),
                self._local_time(row["planned_finish"]) if row["planned_finish"] else "",
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if column == 0:
                    cell.setData(Qt.ItemDataRole.UserRole, row)
                self.work_list.setItem(index, column, cell)

    def _save_preferences(self, *args):
        if self.report is None or self._initial_filters:
            return
        self._settings.setValue(self._state_key, json.dumps(self._view_state()))

    def _view_state(self):
        return {
            "project_id": self.project.currentData(),
            "plan_ids": self.plans.currentData(),
            "layer_ids": self.layers.currentData(),
            "performer_ids": self.performers.currentData(),
            "states": self.states.currentData(),
            "search": self.search.text(),
            "view": self._tab_keys[self.tabs.currentIndex()],
            "start": self.start.dateTime().toMSecsSinceEpoch(),
            "end": self.end.dateTime().toMSecsSinceEpoch(),
            "as_of": self.as_of.dateTime().toMSecsSinceEpoch(),
            "live": self.live_snapshot.isChecked(),
            "end_follows_now": self._end_follows_now,
            "include_archive": self.include_archive.isChecked(),
        }

    def _restore_period(self, value):
        for field, widget in (("start", self.start), ("end", self.end), ("as_of", self.as_of)):
            milliseconds = value.get(field)
            if type(milliseconds) is int and 0 <= milliseconds <= 253402300799000:
                widget.blockSignals(True)
                widget.setDateTime(QDateTime.fromMSecsSinceEpoch(milliseconds))
                widget.blockSignals(False)
        self._end_follows_now = value.get("end_follows_now", True) is True
        self.live_snapshot.setChecked(value.get("live", True) is True)

    def _named_views(self):
        try:
            value = json.loads(str(self._settings.value(self._views_key, "{}")))
        except (TypeError, ValueError):
            return {}
        return {name: state for name, state in value.items() if isinstance(state, dict)} if isinstance(value, dict) else {}

    def _save_named_view(self):
        if self.report is None:
            return
        name, confirmed = QInputDialog.getText(
            self, self._t("Сохранить вид", "Save view"), self._t("Название вида", "View name"),
        )
        name = name.strip()
        if confirmed and name:
            views = self._named_views()
            views[name] = self._view_state()
            self._settings.setValue(self._views_key, json.dumps(views))
            self.status.setText(self._t(f"Вид «{name}» сохранён", f"Saved view {name}"))

    def _open_named_view(self):
        views = self._named_views()
        if not views:
            self.status.setText(self._t("Сохранённых видов пока нет", "No saved views yet"))
            return
        name, confirmed = QInputDialog.getItem(
            self, self._t("Открыть вид", "Open view"), self._t("Сохранённый вид", "Saved view"),
            sorted(views), editable=False,
        )
        if not confirmed:
            return
        self._apply_view(views[name])

    def _apply_view(self, value):
        self._initial_filters = value
        project = value.get("project_id")
        if not self._fixed_project and project != self.project.currentData():
            index = self.project.findData(project)
            if index >= 0:
                self.project.blockSignals(True)
                self.project.setCurrentIndex(index)
                self.project.blockSignals(False)
                try:
                    self._capacities = self._capacity_preferences()
                except (TypeError, ValueError):
                    self._capacities = {}
        for combo in (self.plans, self.layers, self.performers, self.states):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(value.get("states"))) if combo is self.states else 0)
            combo.blockSignals(False)
        self._restore_period(value)
        self.include_archive.setChecked(value.get("include_archive") is True)
        self._drilldown = None
        self.search.setText(str(value.get("search", "")))
        tab = value.get("view")
        self.tabs.setCurrentIndex(self._tab_keys.index(tab) if tab in self._tab_keys else 0)
        self.refresh()

    def _shared_view(self, operation):
        project_id = self.project.currentData()
        if not project_id or self.report is None:
            return
        catalog = {}
        state = self._view_state()

        def use_catalog():
            if project_id != self.project.currentData():
                return
            entries = {entry["name"]: entry for entry in catalog["items"]}
            if operation == "save":
                name, confirmed = QInputDialog.getText(
                    self, self._t("Общий вид", "Shared view"), self._t("Название вида", "View name"),
                )
            elif entries:
                title = self._t("Открыть общий вид", "Open shared view") if operation == "open" else self._t(
                    "Удалить общий вид", "Delete shared view",
                )
                name, confirmed = QInputDialog.getItem(
                    self, title, self._t("Выберите вид", "Choose a view"), sorted(entries), editable=False,
                )
            else:
                self.status.setText(self._t("Общих видов пока нет", "No shared views yet"))
                return
            name = name.strip()
            if not confirmed or not name:
                return
            current = next((entry for label, entry in entries.items() if label.casefold() == name.casefold()), None)
            if operation == "open":
                self._apply_view(current["filters"])
                return
            command = {"expected_revision": catalog["revision"], "idempotency_key": str(uuid4())}
            if operation == "save":
                identifier = current["id"] if current else str(uuid4())
                self._run(
                    lambda: self.service.save_shared_work_view(
                        project_id, identifier, {"name": name, "filters": state}, **command,
                    ),
                    lambda _: self.status.setText(self._t(f"Общий вид «{name}» сохранён", f"Shared view {name} saved")),
                )
            else:
                self._run(
                    lambda: self.service.delete_shared_work_view(project_id, current["id"], **command),
                    lambda _: self.status.setText(self._t(f"Общий вид «{name}» удалён", f"Shared view {name} deleted")),
                )

        self._run(
            lambda: self.service.list_shared_work_views(project_id), catalog.update,
            after_success=use_catalog,
        )

    def show_task(self, item):
        row = item.data(Qt.ItemDataRole.UserRole)
        self._show_row(row)

    def _show_row(self, row):
        if not row:
            return
        self._selected_task = row
        self.view_frames.setVisible(bool(self._open_work_frames and self.live_snapshot.isChecked()
                                         and len(row["layer_ids"]) == 1
                                         and (row["frame_ids"] or row.get("is_frame_viewing"))))
        can_confirm = (self.live_snapshot.isChecked() and row.get("is_frame_viewing")
                       and row.get("plan_state") == "active" and row["state"] in {"planned", "running", "in_review"})
        self.confirm_view.setVisible(bool(can_confirm))
        self.confirm_view.setEnabled(self._viewed_reference == (self._reference(row), row.get("plan_revision")))
        self.cancel_task.setVisible(bool(self.live_snapshot.isChecked() and not row.get("work_order_ids")
                                         and "cancelled" in row.get("allowed_transitions", ())))
        responsible = row.get("responsible_performer_id")
        self._update_issue_action(row)
        performer = self._performer_names.get(row["performer_id"], self._t("Не назначен", "Unassigned"))
        values = (
            (self._t("Состояние", "State"), self._state(row["state"])),
            (self._t("Выполнено", "Progress"),
             f'{row["progress_fraction"]:.0%}' if row.get("progress_fraction") is not None else None),
            (self._t("Исполнитель", "Performer"), performer),
            (self._t("Ответственный", "Responsible person"), self._performer_names.get(responsible, responsible)),
            (self._t("Срок", "Due"), self._local_time(row["planned_finish"]) if row["planned_finish"] else self._t("Не задан", "No due date")),
            (self._t("Причина блокировки", "Blocking reason"), row["blocking_reason"]),
            (self._t("Номер", "Number"), self._reference(row).short_label),
            (self._t("Тип", "Type"), work_kind_label(row.get("kind"), self._t)),
            (self._t("Архив", "Archive"), self._t("В архиве", "Archived") if row.get("archived") else None),
            (self._t("План", "Plan"), row["plan_title"]),
            (self._t("Этап", "Stage"), " › ".join(row["hierarchy"])),
            (self._t("Слои", "Layers"), ", ".join(self._layer_names.get(i, i) for i in row["layer_ids"])),
            (self._t("Выдача кадров", "Frame issuance"), self._t("Выданы", "Issued") if row.get("work_order_ids") else None),
            (self._t("Кадров в работе", "Frames in scope"), len(row["frame_ids"]) or None),
            (self._t("Плановые часы", "Planned hours"), row["planned_effort_hours"]),
            (self._t("Зарегистрированные часы", "Reported hours"), row["reported_effort_hours"]),
            (self._t("Учтено часов за период", "Hours logged in period"), row.get("effort_hours_in_period")),
            (self._t("Возраст открытой работы, ч", "Open work age, hours"), row.get("open_age_hours")),
            (self._t("Время до приёмки, ч", "Lead time, hours"), row["lead_hours"]),
            (self._t("Цикл, ч", "Cycle time, hours"), row["cycle_hours"]),
        )
        html = f"<h3>{escape(row['title'])}</h3>" + "".join(
            f"<b>{escape(label)}:</b> {escape(self._format(value))}<br>"
            for label, value in values
            if value is not None and value != ""
        )
        participants = issue_participant_text(row.get("work_order_ids", ()), self._issued_participants, self._t)
        if participants:
            html += f"<p>{escape(participants).replace(chr(10), '<br>')}</p>"
        for criterion in row["criteria"]:
            html += f"<p>{'✓' if criterion['satisfied'] else '○'} {escape(criterion['description'])}</p>"
        if row.get("description"):
            description = escape(row["description"]).replace("\n", "<br>")
            html += f"<p>{description}</p>"
        for reason in row.get("return_reasons_in_period", ()):
            html += f"<p>{self._t('Причина возврата', 'Return reason')} · {escape(reason)}</p>"
        comments = [change for change in row["changes"] if change["operation"] == "record_comment"]
        if comments:
            html += f"<h4>{self._t('Комментарии', 'Comments')}</h4>"
            for comment in comments:
                who = escape(comment["actor_name"] or self._format(None))
                at = escape(self._local_time(comment["at"]))
                body = escape(comment["department_comment"]).replace("\n", "<br>")
                html += f"<p><b>{who} · {at}</b><br>{body}</p>"
        self.details.setHtml(html)
        self.changes.setRowCount(len(row["changes"]))
        for r, change in enumerate(row["changes"]):
            for col, value in enumerate(
                (
                    self._local_time(change["at"]),
                    self._state(change["state"]),
                    change.get("actor_name") or self._format(None),
                )
            ):
                self.changes.setItem(r, col, QTableWidgetItem(value))
        self.detail_panel.show()
        self.detail_tabs.setCurrentWidget(self.details)
        if not self._detail_width_initialized:
            width = self.splitter.width()
            detail_width = min(520, max(self.detail_panel.minimumWidth(), width // 3))
            self.splitter.setSizes([max(1, width - detail_width), detail_width])
            self._detail_width_initialized = True

    def _reference(self, row) -> WorkReference:
        return WorkReference(self.report["project_id"], row["plan_id"], row["item_id"])

    @staticmethod
    def _issuable_scope(row):
        return issuable_frame_scope(
            row.get("plan_state"), row["state"], row.get("archived"), row["layer_ids"], row["frame_ids"],
            row.get("work_order_ids", ()),
        )

    def _update_issue_action(self, row):
        responsible = row.get("responsible_performer_id")
        can_issue = bool(
            self._issue_planned_frames and self.live_snapshot.isChecked()
            and self._issuable_scope(row) and (
                row["performer_id"] in self._issue_recipients or (responsible and responsible in self._issue_recipients)
            )
        )
        update_issue_button(
            self.issue_button, self.service, self._reference(row) if self._issue_planned_frames and self.live_snapshot.isChecked() else None,
            can_issue=can_issue, translate=self._t,
        )

    def _view_selected_frames(self):
        from kraken_manager.domain.planning import WorkScope

        row = self._selected_task
        if (row and self._open_work_frames and self.live_snapshot.isChecked() and self.report
                and self.report["project_id"] == self.project.currentData()):
            scope = WorkScope(layer_ids=tuple(row["layer_ids"]), frame_ids=tuple(row["frame_ids"]))
            if self._open_work_frames(self.report["project_id"], scope):
                self._viewed_reference = (self._reference(row), row.get("plan_revision"))
                self._show_row(row)

    def _change_selected_task(self, operation):
        row = self._selected_task
        if (not row or not self.live_snapshot.isChecked() or self._worker is not None
                or self.report["project_id"] != self.project.currentData()):
            return
        args = {"item_id": row["item_id"]}
        if operation == "move_item":
            if "cancelled" in row["transitions_requiring_reason"]:
                reason, ok = QInputDialog.getText(self, self._t("Отменить задачу", "Cancel task"),
                                                  self._t("Причина отмены", "Cancellation reason"))
                if not ok or not reason.strip():
                    return
                args["reason"] = reason.strip()
            elif QMessageBox.question(self, self._t("Отменить задачу", "Cancel task"),
                                      self._t("Отменить выбранную задачу?", "Cancel the selected task?")) != QMessageBox.StandardButton.Yes:
                return
            args["state"] = "cancelled"
        command = partial(self.service.mutate_work_plan, project_id=self.report["project_id"], plan_id=row["plan_id"],
                          expected_revision=row["plan_revision"], principal=self.principal, operation=operation,
                          arguments=args, idempotency_key=str(uuid4()))
        self._run(command, lambda _plan: self._close_details(), after_success=self.refresh)

    def _issue_selected(self):
        row = self._selected_task
        if not (row and self.issue_button.isEnabled() and self.live_snapshot.isChecked()
                and self.report and self.report["project_id"] == self.project.currentData()):
            return
        if self._issue_planned_frames(self._reference(row)):
            self.framesIssued.emit()
            self.refresh()
        else:
            self._update_issue_action(row)

    def _copy_link(self):
        if self._selected_task and self.report and self.report["project_id"] == self.project.currentData():
            QApplication.clipboard().setText(str(self._reference(self._selected_task)))

    def _activate(self, row):
        if row and self.report and self.report["project_id"] == self.project.currentData():
            self.workItemActivated.emit(row["plan_id"], row["item_id"])

    def _open_task(self, item):
        self._activate(item.data(Qt.ItemDataRole.UserRole))

    def _metric_selected(self, row, column):
        if self.report is None or row < 0:
            return
        key = self.metrics.item(row, 0).data(Qt.ItemDataRole.UserRole)

        def matches(item):
            if key == "total_items":
                return True
            if key == "reported_effort_hours":
                return item["reported_effort_hours"] > 0
            if key in {"effort_hours_in_period", "planned_effort_hours"}:
                return (item.get(key) or 0) > 0
            if key == "created_items_in_period":
                return bool(item.get("created_in_period"))
            if key == "completed_plans":
                return False
            if not item["is_leaf"]:
                return False
            if key == "mean_open_age_hours":
                return item.get("open_age_hours") is not None
            if key == "returns_in_period":
                return (item.get("returns_in_period") or 0) > 0
            if key in {"accepted_items", "readiness_fraction", "accepted_frame_scope_count"}:
                return item["state"] == "accepted"
            if key == "mean_lead_hours":
                return item["lead_hours"] is not None
            if key == "mean_cycle_hours":
                return item["cycle_hours"] is not None
            if key.startswith("rework"):
                return item["rework_attempts"] > 0
            if key.startswith("acceptance"):
                return item["acceptances_in_period"] is not None and item["acceptances_in_period"] > 0
            if key == "overdue_items":
                return item["overdue"]
            if key == "reported_effort_hours":
                return item["reported_effort_hours"] > 0
            if key == "measured_compute_utilization":
                return False
            return True

        self._drilldown = {(item["plan_id"], item["item_id"]) for item in self.report["items"] if matches(item)}
        self._render_board()
        self.tabs.setCurrentIndex(0)

    def _clear_drilldown(self):
        self._drilldown = None
        self._render_board()

    def _workload_selected(self, row, column):
        identifier = self.workload.item(row, 0).data(Qt.ItemDataRole.UserRole)
        if identifier is None:
            self._drilldown = {(i["plan_id"], i["item_id"]) for i in self.report["items"] if i["performer_id"] is None}
            self._render_board()
            self.tabs.setCurrentIndex(0)
            return
        index = self.performers.findData(identifier)
        if index >= 0:
            self.performers.setCurrentIndex(index)

    def _baseline_selected(self, row, column):
        key = self.baselines.item(row, 0).data(Qt.ItemDataRole.UserRole)
        item = next((r for r in self.report["items"] if (r["plan_id"], r["item_id"]) == key), None)
        if item:
            card = QListWidgetItem()
            card.setData(Qt.ItemDataRole.UserRole, item)
            self.show_task(card)

    def _capacity_selected(self):
        identifier = self.capacity_performer.currentData()
        self.capacity.setValue(self._capacities.get(identifier, 0))
        self.preview_capacity.setEnabled(bool(identifier and self.report))
        self.scenario.hide()

    def _preview_capacity(self):
        report = self.report
        identifier = self.capacity_performer.currentData()
        if not report or not identifier or report["project_id"] != self.project.currentData():
            return
        capacities = dict(self._capacities)
        hours = self.capacity.value()
        if hours:
            capacities[identifier] = hours
        else:
            capacities.pop(identifier, None)
        request = {key: datetime.fromisoformat(report[key]) for key in ("as_of", "start", "end")}
        request.update(report["filters"], capacity_by_performer=capacities)
        person = self.capacity_performer.currentText()
        self.scenario.hide()

        def loaded(result):
            def finish(data):
                value = data["forecast"]["execution_finish_at"]
                return self._local_time(value) if value else self._t("Нет данных", "Unknown")

            available = (
                self._t(f"{hours:g} ч/день", f"{hours:g} h/day")
                if hours else self._t("доступные часы не заданы", "no declared hours")
            )
            self.scenario.setText(self._t(
                f"Сценарий для {person} · {available}. Срок {finish(report)} → {finish(result)}",
                f"Scenario for {person} · {available}. Finish {finish(report)} → {finish(result)}",
            ))
            self.scenario.show()

        self._run(lambda: self.service.work_plan_analytics(
            report["project_id"], principal=self.principal, **request,
        ), loaded)

    def _set_capacity(self):
        identifier = self.capacity_performer.currentData()
        if not identifier:
            return
        if self.capacity.value():
            self._capacities[identifier] = self.capacity.value()
        else:
            self._capacities.pop(identifier, None)
        self._settings.setValue(self._preference_key(), json.dumps(self._capacities))
        self.refresh()

    def _preference_key(self):
        return f"planning/capacity/{self._fixed_project or self.project.currentData()}/{self.principal.id}"

    def _capacity_preferences(self):
        data = json.loads(str(self._settings.value(self._preference_key(), "{}")))
        if not isinstance(data, dict):
            return {}
        return {
            key: value
            for key, value in data.items()
            if isinstance(key, str)
            and isinstance(value, (float, int))
            and not isinstance(value, bool)
            and isfinite(value)
            and value > 0
        }

    def _project_changed(self):
        for combo in (self.plans, self.layers, self.performers):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        try:
            self._capacities = self._capacity_preferences()
        except (ValueError, TypeError):
            self._capacities = {}
        self._drilldown = None
        self.refresh()

    def export(self, extension):
        if self.report is None or self.report["project_id"] != self.project.currentData():
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            self._t("Экспорт аналитики работ", "Export work analytics"),
            f"work-plans.{extension}",
            f"{extension.upper()} (*.{extension})",
        )
        if path:
            report = self.report
            method = ReportService().write_work_plan_csv if extension == "csv" else ReportService().write_work_plan_xlsx
            self._run(
                lambda: method(path, report),
                lambda result: self.status.setText(self._t("Сохранено: ", "Saved: ") + str(result)),
            )


def install_works_page(
    shell, service, principal, background_workers, *, issue_planned_frames: IssuePlannedFrames | None = None,
    open_work_frames=None, open_issued_work=None, cancel_issued_work=None,
):
    from kraken_hub.presentation.qt.parts.my_work_panel import _load_on_first_show
    from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog

    page = shell.page("works")
    if page is None or not hasattr(service, "work_plan_analytics"):
        return
    board = WorkPlanBoardWidget(
        service, principal, background_workers=background_workers, refresh_on_init=False,
        issue_planned_frames=issue_planned_frames,
        open_work_frames=open_work_frames,
    )
    sections = QTabWidget()
    sections.setObjectName("worksSections")
    sections.setTabBarAutoHide(True)
    sections.addTab(board, "По проектам")
    page.set_content(sections)
    _load_on_first_show(board, board.refresh)

    def open_plans(project_id, initial_work=None):
        dialog = WorkPlanningDialog(
            service,
            principal,
            project_id,
            shell,
            background_workers=background_workers,
            initial_work=initial_work, issue_planned_frames=issue_planned_frames,
            open_work_frames=open_work_frames,
            open_issued_work=open_issued_work, cancel_issued_work=cancel_issued_work,
        )
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda _: board.refresh())
        dialog.show()

    board.workPlansRequested.connect(open_plans)
    board.workItemActivated.connect(
        lambda plan_id, item_id: open_plans(board.project.currentData(), (plan_id, item_id))
    )
    sections.open_department_project_work = lambda project_id, plan_id, item_id: open_plans(project_id, (plan_id, item_id))
    refresh_works_department(shell, service, background_workers)


def refresh_works_department(shell, service, background_workers):
    from kraken_hub.presentation.qt.department_panel import DepartmentPanel
    from kraken_hub.presentation.qt.parts.my_work_panel import _load_on_first_show
    from kraken_manager.domain.identity import SystemRole

    page = shell.page("works")
    sections = page.findChild(QTabWidget, "worksSections") if page is not None else None
    if sections is None:
        return
    remote = getattr(service, "remote", None)
    account = getattr(getattr(remote, "auth", None), "principal", None)
    admin = account is not None and SystemRole.SERVER_ADMIN in account.system_roles
    manager = account is not None and SystemRole.DEPARTMENT_MANAGER in account.system_roles
    previous = sections.widget(0)
    if isinstance(previous, DepartmentPanel):
        if (admin or manager) and previous.matches_account(remote) and previous.can_edit_roster == admin:
            return
        sections.removeTab(0)
        previous.hide()
        previous.retire()
    if admin or manager:
        department = DepartmentPanel(remote, background_workers, can_edit_roster=admin)
        department.projectWorkRequested.connect(sections.open_department_project_work)
        _load_on_first_show(department, department.refresh)
        sections.insertTab(0, department, "Отдел")
        sections.setCurrentWidget(department)


class WorkPlanBoardDialog(QDialog):
    def __init__(
        self, service, principal, project_id, parent=None, *, language="Русский", background_workers=None,
        issue_planned_frames: IssuePlannedFrames | None = None,
        open_work_frames=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Work board" if language == "English" else "Доска инженерных работ")
        self.resize(1300, 900)
        layout = QVBoxLayout(self)
        self.board = WorkPlanBoardWidget(
            service, principal, project_id, self, language=language, background_workers=background_workers,
            issue_planned_frames=issue_planned_frames,
            open_work_frames=open_work_frames,
        )
        layout.addWidget(self.board)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def reject(self):
        if self.board._worker is None:
            super().reject()

    def closeEvent(self, event):
        if self.board._worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)
