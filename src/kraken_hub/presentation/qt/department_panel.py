"""Department roster, manual work entry and employee timeline."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from PyQt6.QtCore import QDate, QDateTime, QTime, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from kraken_hub.presentation.qt.department_dialogs import (
    PRIORITIES,
    TASK_ACTIONS,
    DepartmentTaskActionDialog,
    NewDepartmentTaskDialog,
    dialog_buttons,
)
from kraken_hub.presentation.qt.department_inbox import DepartmentInbox
from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread
from kraken_hub.presentation.qt.work_kind_labels import work_kind_label
from kraken_core.settings import QSettings
from kraken_manager.domain.work_reference import DepartmentTaskReference, WorkReference

_STATES = {
    "planned": "Запланировано",
    "running": "В работе",
    "blocked": "Заблокировано",
    "in_review": "На приёмке",
    "accepted": "Принято",
    "cancelled": "Отменено",
    "recorded_completed": "Выполнение внесено вручную",
}
_EVENTS = {
    "add_item": "Добавлена задача",
    "apply_template": "Добавлена из шаблона",
    "assign": "Назначен исполнитель",
    "record_progress": "Записан прогресс",
    "revise_item": "Изменены параметры",
    "move_item": "Изменено состояние",
    "satisfy_criterion": "Подтверждён критерий",
    "confirm_viewed": "Подтверждён просмотр",
    "link_execution": "Добавлена связь с заданием",
    "manual_completed": "Выполнение внесено вручную",
    "schedule": "Изменены сроки или исполнитель",
    "bulk_assign": "Назначен исполнитель",
    "start": "Начата работа",
    "submit": "Сдано на приёмку",
    "return": "Возвращено на доработку",
    "reopen": "Открыто повторно",
    "archive": "Отправлено в архив",
    "restore": "Восстановлено из архива",
    "accept": "Принято",
    "complete": "Выполнено",
    "block": "Работа заблокирована",
    "cancel": "Отменено",
    "link": "Привязано задание Kraken",
    "log_time": "Учтено время",
}


class _CalendarTable(QTableWidget):
    def __init__(self, moved):
        super().__init__()
        self.moved = moved
        self.origin = None

    def mousePressEvent(self, event):
        self.origin = event.position().toPoint() if event.button() == Qt.MouseButton.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        origin, self.origin = self.origin, None
        target = event.position().toPoint()
        if origin is not None and (target - origin).manhattanLength() >= QApplication.startDragDistance():
            source_cell, target_cell = self.indexAt(origin), self.indexAt(target)
            bar = self.item(source_cell.row(), source_cell.column())
            if (
                source_cell.isValid()
                and target_cell.isValid()
                and source_cell.column() > 0
                and target_cell.column() > 0
            ):
                if bar is not None and bar.data(Qt.ItemDataRole.UserRole):
                    self.moved(source_cell.row(), source_cell.column(), target_cell.row(), target_cell.column())
                    return
        super().mouseReleaseEvent(event)


def _secondary_button(text: str) -> QPushButton:
    button = QPushButton(text)
    button.setProperty("boardSecondary", True)
    return button


def _stamp(value: datetime) -> str:
    return value.astimezone().strftime("%d.%m.%Y %H:%M")


_ATTENTION = {
    "response_overdue": "Просрочено назначение",
    "overdue": "Просрочено выполнение",
    "blocked": "Заблокировано",
    "in_review": "На приёмке",
    "queue": "Без назначения",
}


def _attention(task):
    if task.get("archived") or task["state"] in {"accepted", "cancelled", "recorded_completed"}:
        return ()
    reasons = [key for key in ("response_overdue", "overdue") if task.get(key)]
    if task["workflow_state"] in {"blocked", "in_review"}:
        reasons.append(task["workflow_state"])
    if not task["current_performer_id"]:
        reasons.append("queue")
    return tuple(reasons)


def _queue_due(task):
    return (task.get("response_due_at") if not task["current_performer_id"] else None) or task["planned_finish"]


def _priority_label(task):
    value = task.get("priority", 0)
    return PRIORITIES[value] if 0 <= value < len(PRIORITIES) else str(value)


def _queue_order(task):
    reasons = _attention(task)
    due = _queue_due(task)
    return (
        next((index for index, key in enumerate(_ATTENTION) if key in reasons), len(_ATTENTION)),
        -task.get("priority", 0), due is None, datetime.fromisoformat(due) if due else None, task["title"].casefold(),
    )


class DepartmentPanel(QWidget):
    projectWorkRequested = pyqtSignal(str, str, str)

    def __init__(self, server, background_workers, *, personal=False, can_edit_roster=True):
        super().__init__()
        self.server = server
        self.workers = background_workers
        self._worker = None
        self._retired = False
        self.personal = personal
        self.can_edit_roster = can_edit_roster
        self._settings = QSettings("Kraken", "KrakenHub")
        remote = getattr(server, "base_url", "")
        account = getattr(getattr(server, "auth", None), "principal", None)
        self._account_id = account.id if account is not None else None
        self._notification_key = (
            f"department/activity/{sha256(remote.encode()).hexdigest()[:16]}/{account.id}"
            if remote and account is not None else None
        )
        self._followed = self._load_followed()
        self.report = None
        self._key = None
        self._period = None
        self._pending_selection = None
        self._cells = {}
        self.setObjectName("departmentPersonal" if personal else "departmentPanel")
        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        root.addLayout(controls)
        today = QDate.currentDate()
        self.start = QDateEdit(today.addDays(1 - today.dayOfWeek()))
        self.end = QDateEdit(self.start.date().addDays(6))
        for label, editor in (("С", self.start), ("По", self.end)):
            editor.setCalendarPopup(True)
            editor.setDisplayFormat("dd.MM.yyyy")
            controls.addWidget(QLabel(label))
            controls.addWidget(editor)
        for name, offset in (("← Неделя", -7), ("Неделя →", 7)):
            button = _secondary_button(name)
            controls.addWidget(button)
            button.clicked.connect(lambda _=False, days=offset: self._shift(days))
        refresh = _secondary_button("Обновить")
        refresh.clicked.connect(self.refresh)
        controls.addWidget(refresh)
        controls.addStretch()
        self.roster_button = _secondary_button("Состав отдела")
        self.roster_button.clicked.connect(self.edit_roster)
        controls.addWidget(self.roster_button)
        self.roster_button.setVisible(can_edit_roster and not personal)
        self.add_button = QPushButton("Добавить задачу")
        self.add_button.clicked.connect(self.add_task)
        controls.addWidget(self.add_button)
        self.capacity_button = _secondary_button("Доступные часы")
        self.capacity_button.clicked.connect(self.edit_capacity)
        controls.addWidget(self.capacity_button)
        self.escalation_button = _secondary_button("Просрочки…")
        self.escalation_button.setVisible(not personal and hasattr(server, "department_preview_overdue"))
        self.escalation_button.clicked.connect(self._preview_overdue)
        controls.addWidget(self.escalation_button)
        self.export_timeline = _secondary_button("Экспорт таймлайна")
        export_menu = QMenu(self.export_timeline)
        for extension in ("csv", "xlsx"):
            export_menu.addAction(extension.upper()).triggered.connect(
                lambda _, kind=extension: self._export_timeline(kind),
            )
        self.export_timeline.setMenu(export_menu)
        controls.addWidget(self.export_timeline)
        self.status = QLabel("Загрузка состава отдела…")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.views = QTabWidget()
        root.addWidget(self.views, 1)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.timeline_page = splitter
        self.views.addTab(splitter, "Таймлайн")
        self.timeline = QTableWidget()
        self.timeline.setObjectName("departmentTimeline")
        self.timeline.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.timeline.setWordWrap(True)
        self.timeline.horizontalHeader().setDefaultSectionSize(132)
        self.timeline.verticalHeader().setDefaultSectionSize(56)
        self.timeline.currentCellChanged.connect(self._select_cell)
        splitter.addWidget(self.timeline)
        side = QWidget()
        layout = QVBoxLayout(side)
        self.selection = QLabel("Задачи сотрудника")
        layout.addWidget(self.selection)
        self.tasks = QListWidget()
        self.tasks.setObjectName("departmentTasks")
        self.tasks.setWordWrap(True)
        self.tasks.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tasks.currentItemChanged.connect(self._show_task)
        layout.addWidget(self.tasks)
        self.action = QComboBox()
        self.action.setObjectName("departmentAction")
        self.action_button = QPushButton("Выполнить")
        self.action_button.clicked.connect(self.run_action)
        self.project_button = _secondary_button("Открыть карточку работы")
        self.project_button.clicked.connect(self._open_project_task)
        self.project_button.hide()
        actions = QHBoxLayout()
        actions.addWidget(self.action, 1)
        actions.addWidget(self.action_button)
        layout.addLayout(actions)
        layout.addWidget(self.project_button)
        self.copy_project_link = _secondary_button("Копировать ссылку на задачу")
        self.copy_project_link.clicked.connect(self._copy_project_link)
        self.copy_project_link.hide()
        layout.addWidget(self.copy_project_link)
        self.follow_button = _secondary_button("Следить за задачей")
        self.follow_button.clicked.connect(self._toggle_follow)
        self.follow_button.hide()
        layout.addWidget(self.follow_button)
        self.details = QTextBrowser()
        self.details.setObjectName("departmentTaskDetails")
        layout.addWidget(self.details, 2)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        queue = QWidget()
        self.queue_page = queue
        queue_layout = QVBoxLayout(queue)
        self.queue_filter = QComboBox()
        for title, key in (
            ("Без назначения", "queue"),
            ("Просрочено", "overdue"),
            ("Просрочено назначение", "response_overdue"),
            ("Заблокировано", "blocked"),
            ("На приёмке", "in_review"),
            ("Без срока", "no_due"),
            ("Вне состава", "outside"),
            ("Все открытые", "open"),
            ("Архив", "archive"),
        ):
            self.queue_filter.addItem(title, key)
        self.queue_filter.currentIndexChanged.connect(self._fill_queue)
        queue_controls = QHBoxLayout()
        queue_controls.addWidget(self.queue_filter)
        self.queue_project = QComboBox()
        self.queue_project.currentIndexChanged.connect(self._fill_queue)
        queue_controls.addWidget(self.queue_project)
        self.queue_search = QLineEdit()
        self.queue_search.setPlaceholderText("Поиск по названию или исполнителю")
        self.queue_search.textChanged.connect(self._fill_queue)
        queue_controls.addWidget(self.queue_search, 1)
        queue_layout.addLayout(queue_controls)
        self.queue = QTableWidget(0, 6)
        self.queue.setObjectName("departmentQueue")
        self.queue.setHorizontalHeaderLabels(("Задача", "Проект", "Исполнитель", "Состояние", "Срок", "Приоритет"))
        self.queue.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.queue.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        queue_layout.addWidget(self.queue)
        queue_action = _secondary_button("Открыть задачу")
        queue_action.clicked.connect(lambda: self._open_queue(self.queue.currentRow()))
        queue_buttons = QHBoxLayout()
        queue_buttons.addWidget(queue_action)
        self.bulk_assignment_button = QPushButton("Назначить выбранные…")
        self.bulk_assignment_button.setToolTip("Выберите задачи без назначения из одного плана")
        self.bulk_assignment_button.setVisible(hasattr(server, "department_bulk_assign"))
        self.bulk_assignment_button.clicked.connect(self._bulk_assign)
        self.queue.itemSelectionChanged.connect(self._sync_buttons)
        queue_buttons.addWidget(self.bulk_assignment_button)
        queue_buttons.addStretch()
        queue_layout.addLayout(queue_buttons)
        self.queue.cellDoubleClicked.connect(lambda row, _col: self._open_queue(row))
        self.views.addTab(queue, "Очередь")
        self.calendar = _CalendarTable(self._move_calendar_task)
        self.calendar.setObjectName("departmentCalendar")
        self.calendar.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.calendar.setWordWrap(True)
        self.calendar.cellDoubleClicked.connect(self._open_calendar)
        self.views.addTab(self.calendar, "Календарь задач")
        self.load = QTableWidget(0, 7)
        self.load.setObjectName("departmentLoad")
        self.load.setHorizontalHeaderLabels(
            ("Сотрудник", "Осталось по плану", "Доступно", "Перегрузка", "Без оценки", "Без дат", "Учтено часов")
        )
        self.load.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.load.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.views.addTab(self.load, "Загрузка")
        if personal:
            for widget in (self.start, self.end, self.roster_button, self.add_button, self.capacity_button):
                widget.hide()
            for index in range(controls.count()):
                widget = controls.itemAt(index).widget()
                if widget is not None and widget is not refresh:
                    widget.hide()
            self.timeline.hide()
            for index in (3, 2, 1):
                self.views.removeTab(index)
            self.views.setTabBarAutoHide(True)
            self.selection.setText("Мои задачи отдела")
            from PyQt6.QtCore import QTimer

            self.poll = QTimer(self)
            self.poll.setInterval(30_000)
            self.poll.timeout.connect(lambda: self.isVisible() and self.refresh())
            self.poll.start()
        settings_key = (
            f"{self._notification_key}/{'mine' if personal else 'followed'}" if self._notification_key else None
        )
        self.inbox = DepartmentInbox(self._settings, settings_key)
        self.inbox.taskActivated.connect(self._show_inbox_task)
        self.views.addTab(self.inbox, "Уведомления")
        if not personal:
            self._build_overview()
        self._sync_buttons()

    def _build_overview(self):
        self.overview = QWidget()
        layout = QVBoxLayout(self.overview)
        title = QLabel("Требуют внимания")
        font = title.font()
        font.setPointSize(font.pointSize() + 4)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        counters = QHBoxLayout()
        self.attention_buttons = {}
        for key, label in _ATTENTION.items():
            button = _secondary_button(label)
            button.setToolTip(f"Открыть очередь «{label}»")
            button.clicked.connect(lambda _, value=key: self._open_attention_queue(value))
            counters.addWidget(button)
            self.attention_buttons[key] = button
        counters.addStretch()
        layout.addLayout(counters)
        self.attention_table = QTableWidget(0, 5)
        self.attention_table.setHorizontalHeaderLabels(("Причина", "Задача", "Исполнитель", "Срок", "Приоритет"))
        self.attention_table.verticalHeader().hide()
        self.attention_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.attention_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.attention_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.attention_table.cellClicked.connect(self._open_attention_row)
        self.attention_table.cellActivated.connect(self._open_attention_row)
        layout.addWidget(self.attention_table, 1)
        self.attention_empty = QLabel("Задач, требующих внимания, нет.")
        self.attention_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.attention_empty, 1)
        self.attention_empty.hide()
        self.views.insertTab(0, self.overview, "Обзор отдела")
        self.views.setCurrentWidget(self.overview)

    def _open_attention_queue(self, key):
        self.queue_project.setCurrentIndex(0)
        self.queue_search.clear()
        self.queue_filter.setCurrentIndex(self.queue_filter.findData(key))
        self.views.setCurrentWidget(self.queue_page)

    def _open_attention_row(self, row, _column):
        item = self.attention_table.item(row, 0)
        if item is not None:
            self._open_in_side(item.data(Qt.ItemDataRole.UserRole))

    def _fill_overview(self):
        names = {employee["id"]: employee["name"] for employee in self.report["employees"]}
        tasks = sorted((task for task in self._current_tasks() if _attention(task)), key=_queue_order)
        counts = dict.fromkeys(_ATTENTION, 0)
        self.attention_table.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            reasons = _attention(task)
            for reason in reasons:
                counts[reason] += 1
            person = task["current_performer_id"]
            due = _queue_due(task)
            values = (
                _ATTENTION[reasons[0]], task["title"], names.get(person, "Вне состава" if person else "Не назначен"),
                _stamp(datetime.fromisoformat(due)) if due else "—", _priority_label(task),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                item.setData(Qt.ItemDataRole.UserRole, task)
                self.attention_table.setItem(row, column, item)
        for key, button in self.attention_buttons.items():
            button.setText(f"{_ATTENTION[key]} · {counts[key]}")
            button.setEnabled(bool(counts[key]))
        self.attention_empty.setVisible(not tasks)
        self.attention_table.setVisible(bool(tasks))

    def _sync_buttons(self):
        ready = self.report is not None and self._worker is None
        self.roster_button.setEnabled(ready and self.can_edit_roster and not self.personal)
        self.add_button.setEnabled(ready)
        self.capacity_button.setEnabled(ready and bool(self.report["members"]))
        self.escalation_button.setEnabled(ready)
        self.export_timeline.setEnabled(ready and self._period is not None)
        self.action_button.setEnabled(ready and self.action.count() > 0)
        self.bulk_assignment_button.setEnabled(
            ready and bool(self.report["members"]) and bool(self._selected_unassigned()),
        )

    def _run(self, call, loaded, failed=None, *, after_success=None):
        if self._worker is not None or self._retired:
            return
        worker = _BackgroundCallThread(call, parent=self)
        self._worker = worker
        self.workers.add(worker)
        self._sync_buttons()

        succeeded = False

        def finish():
            self.workers.discard(worker)
            self._worker = None
            if self._retired:
                self.deleteLater()
                return
            self._sync_buttons()
            if succeeded and after_success is not None:
                after_success()

        def success(result):
            nonlocal succeeded
            if self._retired:
                return
            loaded(result)
            succeeded = True

        worker.finished.connect(finish)
        worker.finished.connect(worker.deleteLater)
        worker.succeeded.connect(success)
        worker.failed.connect(failed or (lambda error: self.status.setText(f"Не удалось загрузить данные: {error}")))
        worker.start()

    def retire(self):
        self._retired = True
        if self._worker is None:
            self.deleteLater()

    def matches_account(self, remote):
        account = getattr(getattr(remote, "auth", None), "principal", None)
        return self.server is remote and self._account_id == getattr(account, "id", None)

    def _shift(self, days):
        if self._worker is None:
            self.start.setDate(self.start.date().addDays(days))
            self.end.setDate(self.end.date().addDays(days))
            self.refresh()

    def refresh(self):
        if self._worker is not None:
            return
        if self.personal:
            self._run(self.server.department_my_tasks, self._display_personal)
            return
        first, last = self.start.date(), self.end.date()
        if not 0 <= first.daysTo(last) <= 61:
            self.status.setText("Выберите период от 1 до 62 дней.")
            return
        start, end = self._period_bounds(first, last)
        self.status.setText("Загрузка таймлайна…")
        self._run(
            lambda: self.server.department_timeline(start, end),
            lambda report: self._display(report, first, last),
        )

    @staticmethod
    def _period_bounds(first, last):
        start = datetime.fromtimestamp(QDateTime(first, QTime(0, 0)).toMSecsSinceEpoch() / 1000, UTC)
        next_day = datetime.fromtimestamp(QDateTime(last.addDays(1), QTime(0, 0)).toMSecsSinceEpoch() / 1000, UTC)
        return start, next_day - timedelta(microseconds=1)

    def _export_timeline(self, extension):
        from kraken_manager.infrastructure.reports.department_timeline_export import write_csv, write_xlsx

        if self._period is None or self.report is None:
            return
        start, end = self._period_bounds(*self._period)
        report = self.report
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт таймлайна отдела", f"Таймлайн.{extension}", f"{extension.upper()} (*.{extension})",
        )
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != f".{extension}":
            destination = destination.with_suffix(f".{extension}")
        writer = write_csv if extension == "csv" else write_xlsx
        self._run(
            lambda: writer(destination, report, start=start.astimezone(), end=end.astimezone()),
            lambda _: self.status.setText("Таймлайн сохранён."),
            lambda error: self.status.setText(f"Не удалось сохранить таймлайн. {error}"),
        )

    def _display(self, report, first, last):
        self.report, self._period = report, (first, last)
        employees = report["employees"]
        days = [first.addDays(i) for i in range(first.daysTo(last) + 1)]
        self._cells = defaultdict(list)
        all_tasks = defaultdict(list)
        for task in report["tasks"]:
            performer = task["performer_id"]
            all_tasks[performer].append(task)
            dates = defaultdict(list)
            for event in task["events"]:
                day = _local_day(event["at"])
                dates[day].append((task, event))
            plan_start = task["planned_start"]
            plan_finish = task["planned_finish"]
            if plan_start or plan_finish:
                a, b = _local_day(plan_start or plan_finish), _local_day(plan_finish or plan_start)
                for day in days:
                    if a <= day <= b:
                        dates[day].append((task, None))
            for day, entries in dates.items():
                self._cells[(performer, day)].extend(entries)

        self._tasks_by_employee = all_tasks
        self.timeline.blockSignals(True)
        self.timeline.clear()
        self.timeline.setRowCount(len(employees))
        self.timeline.setColumnCount(len(days) + 1)
        self.timeline.setHorizontalHeaderLabels(["Сотрудник", *(day.toString("dd.MM") for day in days)])
        self.timeline.verticalHeader().hide()
        header = self.timeline.horizontalHeader()
        header.setMinimumSectionSize(154)
        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch if len(days) <= 7 else QHeaderView.ResizeMode.Interactive
        )
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.timeline.setColumnWidth(0, 168)
        for row, person in enumerate(employees):
            self.timeline.setItem(row, 0, QTableWidgetItem(person["name"]))
            for col, day in enumerate(days, 1):
                entries = self._cells.get((person["id"], day), ())
                if not entries:
                    continue
                planned = [task["title"] for task, event in entries if event is None]
                actual, latest = [], {}
                for task, event in sorted(entries, key=lambda pair: pair[1]["at"] if pair[1] else "", reverse=True):
                    if event is not None:
                        at = datetime.fromisoformat(event["at"]).astimezone().strftime("%H:%M")
                        label = _EVENTS.get(event["action"], "Изменена задача")
                        actual.append(f"{at} · {task['title']} · {label}")
                        latest.setdefault(self._identity(task), f"{at} · {task['title']}")
                preview, full = [], []
                for label, lines, details in (("Факт", list(latest.values()), actual), ("План", planned, planned)):
                    if lines:
                        preview.extend([label, *lines[:2]])
                        if len(lines) > 2:
                            preview.append(f"Ещё задач: {len(lines) - 2}")
                        full.extend([label, *details])
                cell = QTableWidgetItem("\n".join(preview))
                cell.setToolTip("\n".join(full))
                cell.setTextAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
                self.timeline.setItem(row, col, cell)
        self.timeline.resizeRowsToContents()
        self.timeline.blockSignals(False)
        self.status.setText(
            f"{first.toString('dd.MM.yyyy')} — {last.toString('dd.MM.yyyy')} · Сотрудников: {len(employees)}"
            if employees
            else "В этом периоде нет сотрудников. Добавьте их через «Состав отдела»."
        )
        row, col = 0, 0
        if self._key is not None:
            person_id, day = self._key
            row = next((i for i, person in enumerate(employees) if person["id"] == person_id), 0)
            col = days.index(day) + 1 if day in days else 0
        self.timeline.setCurrentCell(row, col)
        self._select_cell(row, col)
        selected_project = self.queue_project.currentData() if self.queue_project.count() else "*"
        self.queue_project.blockSignals(True)
        self.queue_project.clear()
        self.queue_project.addItem("Все проекты", "*")
        self.queue_project.addItem("Задачи отдела", None)
        project_names = {
            task["project_id"]: task["project_name"] for task in self._current_tasks() if task["project_id"]
        }
        for project_id, name in sorted(project_names.items(), key=lambda entry: entry[1].casefold()):
            self.queue_project.addItem(name, project_id)
        self.queue_project.setCurrentIndex(max(0, self.queue_project.findData(selected_project)))
        self.queue_project.blockSignals(False)
        self._fill_queue()
        self._fill_overview()
        self._fill_calendar(days)
        self._fill_load(first, last)
        self._refresh_inbox()
        if self._pending_selection is not None:
            task = next((t for t in self._current_tasks() if self._identity(t) == self._pending_selection), None)
            self._pending_selection = None
            if task is not None:
                self._open_in_side(task)

    def _display_personal(self, tasks):
        previous = self._task_id(self.tasks.currentItem())
        before = None if self.report is None else {self._identity(t) for t in self.report["tasks"]}
        self.report = {"tasks": tasks, "members": []}
        self._fill_tasks(tasks, previous)
        self._refresh_inbox()
        new = sum(self._identity(task) not in before for task in tasks) if before is not None else 0
        self.status.setText(f"Новые назначения: {new}" if new else f"Мои задачи отдела: {len(tasks)}")

    @staticmethod
    def _identity(task):
        return task["plan_id"], task["item_id"]

    def _task_id(self, item):
        return self._identity(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None

    def _fill_tasks(self, tasks, selected=None):
        self.tasks.clear()
        for task in tasks:
            item = QListWidgetItem(f"{task['title']}\n{task['project_name']} · {_STATES[task['state']]}")
            item.setData(Qt.ItemDataRole.UserRole, task)
            self.tasks.addItem(item)
            if selected == self._identity(task):
                self.tasks.setCurrentItem(item)

    def _current_tasks(self):
        if self.report is None:
            return ()
        return (
            *self.report.get("queue", ()),
            *(task for task in self.report["tasks"] if task["performer_id"] == task["current_performer_id"]),
        )

    def _fill_queue(self):
        key = self.queue_filter.currentData()
        names = {person["id"]: person["name"] for person in self.report["employees"]} if self.report else {}
        current = self._current_tasks()
        if key in {"queue", "outside"}:
            tasks = (
                [
                    task
                    for task in self.report.get("queue", ())
                    if bool(task["current_performer_id"]) == (key == "outside")
                ]
                if self.report
                else ()
            )
        elif key == "overdue":
            tasks = [task for task in current if task["overdue"]]
        elif key == "response_overdue":
            tasks = [task for task in current if task.get("response_overdue")]
        elif key == "archive":
            tasks = [task for task in current if task.get("archived")]
        elif key in {"no_due", "open"}:
            tasks = [
                task
                for task in current
                if task["state"] not in {"accepted", "cancelled", "recorded_completed"}
                and (key == "open" or not task["planned_finish"])
            ]
        else:
            tasks = [task for task in current if task["workflow_state"] == key]
        project = self.queue_project.currentData()
        search = self.queue_search.text().strip().casefold()
        tasks = [
            task
            for task in tasks
            if (self.queue_project.count() == 0 or project == "*" or task["project_id"] == project)
            and (
                not search
                or search in task["title"].casefold()
                or search in task.get("description", "").casefold()
                or search in names.get(task["current_performer_id"], "").casefold()
            )
        ]
        if key != "archive":
            tasks = [task for task in tasks if not task.get("archived")]
        tasks.sort(key=_queue_order)
        self.queue.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            response_due = task.get("response_due_at") if task["current_performer_id"] is None else None
            finish = response_due or task["planned_finish"]
            assignee = names.get(
                task["current_performer_id"], "Вне состава" if task["current_performer_id"] else "Не назначен"
            )
            values = (
                task["title"],
                task["project_name"],
                assignee,
                _STATES[task["state"]],
                (("Назначить до " if response_due else "") + _stamp(datetime.fromisoformat(finish))) if finish else "—",
                _priority_label(task),
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, task)
                self.queue.setItem(row, col, item)

    def _fill_calendar(self, days):
        tasks = [
            task
            for task in self._current_tasks()
            if (task["planned_start"] or task["planned_finish"])
            and _local_day(task["planned_start"] or task["planned_finish"]) <= days[-1]
            and _local_day(task["planned_finish"] or task["planned_start"]) >= days[0]
        ]
        names = {person["id"]: person["name"] for person in self.report["employees"]}
        tasks.sort(key=lambda task: (names.get(task["current_performer_id"], ""), task["title"]))
        represented = {task["current_performer_id"] for task in tasks}
        empty_rows = [(identifier, name) for identifier, name in names.items() if identifier not in represented]
        self.calendar.clearSpans()
        self.calendar.clear()
        self.calendar.setColumnCount(len(days) + 1)
        self.calendar.setRowCount(len(tasks) + len(empty_rows))
        self.calendar.setHorizontalHeaderLabels(["Сотрудник и задача", *(day.toString("dd.MM") for day in days)])
        self.calendar.setColumnWidth(0, 248)
        for col in range(1, len(days) + 1):
            self.calendar.setColumnWidth(col, 105)
        for row, task in enumerate(tasks):
            who = names.get(task["current_performer_id"], "Без назначения")
            name = QTableWidgetItem(f"{who} · {task['title']}")
            name.setData(Qt.ItemDataRole.UserRole, task)
            name.setData(Qt.ItemDataRole.UserRole + 1, task["current_performer_id"])
            self.calendar.setItem(row, 0, name)
            left = _local_day(task["planned_start"] or task["planned_finish"])
            right = _local_day(task["planned_finish"] or task["planned_start"])
            columns = [index for index, day in enumerate(days, 1) if left <= day <= right]
            if columns:
                bar = QTableWidgetItem(task["title"])
                bar.setData(Qt.ItemDataRole.UserRole, task)
                bar.setBackground(self.palette().brush(self.palette().ColorRole.Highlight))
                bar.setForeground(self.palette().brush(self.palette().ColorRole.HighlightedText))
                self.calendar.setItem(row, columns[0], bar)
                if len(columns) > 1:
                    self.calendar.setSpan(row, columns[0], 1, len(columns))
        for row, (identifier, name) in enumerate(empty_rows, len(tasks)):
            item = QTableWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole + 1, identifier)
            self.calendar.setItem(row, 0, item)

    def _move_calendar_task(self, row, col, to_row, to_col):
        if self._worker is not None:
            return
        item, target = self.calendar.item(row, 0), self.calendar.item(to_row, 0)
        if item is None or target is None:
            return
        task = item.data(Qt.ItemDataRole.UserRole)
        if task["workflow_state"] in {"accepted", "cancelled"} or (row, col) == (to_row, to_col):
            return
        destination = target.data(Qt.ItemDataRole.UserRole + 1)
        shifted = {**task, "current_performer_id": destination}
        for key in ("schedule_start", "schedule_finish"):
            value = task[key]
            if value:
                date = QDateTime.fromMSecsSinceEpoch(int(datetime.fromisoformat(value).timestamp() * 1000))
                stamp = date.addDays(to_col - col)
                shifted[key] = datetime.fromtimestamp(stamp.toMSecsSinceEpoch() / 1000, UTC).isoformat()
        self._confirm_action(shifted, "schedule")

    def _fill_load(self, first, last):
        from kraken_manager.application.department_workload import load_by_employee

        rows = load_by_employee(
            self.report["tasks"],
            self.report["employees"],
            first.toPyDate(),
            last.toPyDate(),
        )
        self.load.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            values = (
                row["name"],
                f"{row['planned']:.2f} ч",
                "Не задано" if row["available"] is None else f"{row['available']:g} ч",
                "—" if row["available"] is None else f"{max(0, row['planned'] - row['available']):g} ч",
                str(row["without_estimate"]),
                str(row["without_dates"]),
                f"{row['actual']:.2f} ч",
            )
            for col, value in enumerate(values):
                self.load.setItem(
                    row_index, col, QTableWidgetItem(value.replace(".", ",") if col in {1, 2, 3, 6} else value)
                )

    def _select_cell(self, row, col, *_previous):
        self.tasks.clear()
        self.details.clear()
        if self.report is None or not 0 <= row < len(self.report["employees"]):
            self.selection.setText("Задачи сотрудника")
            return
        person = self.report["employees"][row]
        day = self._period[0].addDays(col - 1) if col > 0 else None
        self._key = (person["id"], day)
        self.selection.setText(f"{person['name']} · {day.toString('dd.MM')}" if day else person["name"])
        tasks = self._tasks_by_employee[person["id"]]
        if day:
            ids = {(task["plan_id"], task["item_id"]) for task, _ in self._cells[(person["id"], day)]}
            tasks = [task for task in tasks if (task["plan_id"], task["item_id"]) in ids]
        self._fill_tasks(tasks)
        if not tasks:
            self.details.setPlainText("Нет задач и записей за выбранный период.")

    def _show_task(self, item, _previous):
        self.action.clear()
        self.project_button.hide()
        self.copy_project_link.hide()
        self.follow_button.hide()
        if item is None:
            self.details.clear()
            self._sync_buttons()
            return
        task = item.data(Qt.ItemDataRole.UserRole)
        self.project_button.setVisible(bool(task["project_id"]))
        self.copy_project_link.show()
        self.follow_button.setVisible(not self.personal)
        self.follow_button.setText("Не следить за задачей" if self._identity(task) in self._followed else "Следить за задачей")
        self._fill_actions(task)
        details = [task["title"], task["project_name"], _STATES[task["state"]]]
        if task.get("archived"):
            details.append("В архиве")
        if task.get("kind") and task["kind"] != "task":
            details.append(work_kind_label(task["kind"], lambda ru, _en: ru))
        if task.get("description"):
            details += ["", task["description"]]
        if task["note"]:
            details += ["", task["note"]]
        for key, label in (("planned_start", "Плановое начало"), ("planned_finish", "Плановый срок")):
            if task[key]:
                details.append(f"{label}: {_stamp(datetime.fromisoformat(task[key]))}")
        if task["reported_hours"]:
            hours = f"{task['reported_hours']:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            details.append(f"Учтено за период: {hours} ч")
        if task.get("blocking_reason"):
            details.append(f"Причина блокировки: {task['blocking_reason']}")
        if task.get("response_due_at") and task["current_performer_id"] is None:
            due = _stamp(datetime.fromisoformat(task["response_due_at"]))
            details.append(f"Назначить до {due}")
        if task.get("linked"):
            details += ["", "Связанные работы Kraken"]
            for entry in task["linked"]:
                kind = {"order": "Задание", "review": "Проверка", "job": "Вычисление"}[entry["kind"]]
                details.append(
                    f"{kind} · {_linked_state(entry['state'])} · {_stamp(datetime.fromisoformat(entry['at']))}"
                )
        if task.get("comments"):
            details += ["", "Комментарии"]
            for comment in task["comments"]:
                details += [
                    f"{_stamp(datetime.fromisoformat(comment['at']))} · {comment['actor']}",
                    comment["text"],
                ]
        if task.get("automation"):
            details += ["", "Автоматизация"]
            for entry in task["automation"]:
                at = _stamp(datetime.fromisoformat(entry["at"]))
                action = (
                    "Повышен приоритет за просрочку назначения" if entry.get("reason") == "assignment"
                    else "Повышен приоритет за просрочку выполнения"
                )
                details.append(f"{at} · {entry['actor']} · {action}")
        day = self._key[1] if self._key else None
        for event in sorted(task["events"], key=lambda data: data["at"]):
            if day and _local_day(event["at"]) != day:
                continue
            at, recorded = datetime.fromisoformat(event["at"]), datetime.fromisoformat(event["recorded_at"])
            label = _EVENTS.get(event["action"], "Изменена задача")
            description = f"{_stamp(at)} · {label}"
            if event["action"] != "manual_completed":
                description += f" · {_STATES[event['state']]}"
            if event["action"] == "log_time":
                hours = f"{event['hours']:.2f}".rstrip("0").rstrip(".").replace(".", ",")
                description += f" · +{hours} ч"
            if event["actor"]:
                description += f"\nЗаписал: {event['actor']} · {_stamp(recorded)}"
            if event.get("comment"):
                description += f"\n{event['comment']}"
            details += ["", description]
        self.details.setPlainText("\n".join(details))

    def _open_project_task(self):
        item = self.tasks.currentItem()
        if item is not None:
            task = item.data(Qt.ItemDataRole.UserRole)
            if task["project_id"]:
                self.projectWorkRequested.emit(task["project_id"], task["plan_id"], task["item_id"])

    def _copy_project_link(self):
        item = self.tasks.currentItem()
        if item is not None:
            task = item.data(Qt.ItemDataRole.UserRole)
            if task["project_id"]:
                link = WorkReference(task["project_id"], task["plan_id"], task["item_id"])
            else:
                link = DepartmentTaskReference(task["item_id"])
            QApplication.clipboard().setText(str(link))

    def _load_followed(self):
        if not self._notification_key:
            return set()
        try:
            data = json.loads(str(self._settings.value(self._notification_key + "/watches", "[]")))
        except (TypeError, ValueError):
            return set()
        if not isinstance(data, list):
            return set()
        return {tuple(pair) for pair in data if isinstance(pair, list) and len(pair) == 2
                and all(isinstance(identifier, str) for identifier in pair)}

    def _toggle_follow(self):
        item = self.tasks.currentItem()
        if item is None:
            return
        identity = self._task_id(item)
        if identity in self._followed:
            self._followed.remove(identity)
        else:
            self._followed.add(identity)
        if self._notification_key:
            self._settings.setValue(self._notification_key + "/watches", json.dumps(sorted(self._followed)))
        self._show_task(item, None)
        self._refresh_inbox()

    def _refresh_inbox(self):
        tasks = self.report["tasks"] if self.personal else (
            task for task in self._current_tasks() if self._identity(task) in self._followed
        )
        self.inbox.set_tasks(tasks)

    def _show_inbox_task(self, task):
        self.views.setCurrentWidget(self.timeline_page)
        if self.personal:
            self._fill_tasks(self.report["tasks"], self._identity(task))
        else:
            self._open_in_side(task)

    def _fill_actions(self, task):
        state = task["workflow_state"]
        operations = []
        if task.get("archived"):
            if not self.personal:
                operations.append("restore")
        elif not self.personal and state not in {"accepted", "cancelled"}:
            operations.append("schedule")
        if task["current_performer_id"]:
            if state in {"planned", "blocked"}:
                operations.append("start")
            if state in {"planned", "running"}:
                operations.append("block")
            if state == "running":
                operations += ["submit", "log_time"]
        if not self.personal and not task.get("archived"):
            if state in {"accepted", "cancelled"}:
                operations.append("archive")
            if state == "in_review":
                operations += ["accept", "return"]
            if state == "accepted" and not task.get("plan_closed"):
                operations.append("reopen")
            if state not in {"accepted", "cancelled"}:
                operations.append("cancel")
                if task["project_id"]:
                    operations.append("link")
        if not task.get("plan_closed") and not task.get("archived"):
            operations.append("comment")
        if "allowed_state_actions" in task:
            allowed = set(task["allowed_state_actions"])
            operations = [operation for operation in operations
                          if operation in allowed or operation in {"schedule", "link", "log_time", "comment", "archive", "restore"}]
        for operation in operations:
            self.action.addItem(TASK_ACTIONS[operation], operation)
        self._sync_buttons()

    def _open_queue(self, row):
        item = self.queue.item(row, 0)
        if item is not None:
            self._open_in_side(item.data(Qt.ItemDataRole.UserRole))

    def _selected_unassigned(self):
        tasks = [
            self.queue.item(index.row(), 0).data(Qt.ItemDataRole.UserRole)
            for index in self.queue.selectionModel().selectedRows()
        ]
        if (
            1 <= len(tasks) <= 100
            and all(task["current_performer_id"] is None
                    and task["workflow_state"] == "planned" for task in tasks)
            and len({(task["project_id"], task["plan_id"], task["revision"]) for task in tasks}) == 1
        ):
            return tasks
        return []

    def _bulk_assign(self):
        tasks = self._selected_unassigned()
        if not tasks:
            return
        editor = QDialog(self)
        editor.setWindowTitle("Назначить задачи отдела")
        form = QFormLayout(editor)
        form.addRow(QLabel(f"{tasks[0]['project_name']} · Выбрано задач {len(tasks)}"))
        person = QComboBox()
        for employee in self.report["members"]:
            person.addItem(employee["name"], employee["id"])
        form.addRow("Исполнитель", person)
        dialog_buttons(editor, form, "Назначить")
        if editor.exec() == QDialog.DialogCode.Accepted:
            payload = {"item_ids": [task["item_id"] for task in tasks],
                       "performer_id": person.currentData(), "revision": tasks[0]["revision"]}
            if tasks[0]["project_id"]:
                payload.update(project_id=tasks[0]["project_id"], plan_id=tasks[0]["plan_id"])
            key = str(uuid4())
            self._mutation(lambda: self.server.department_bulk_assign(payload, idempotency_key=key))
        editor.deleteLater()

    def _open_calendar(self, row, column):
        item = self.calendar.item(row, 0)
        if item is not None:
            task = item.data(Qt.ItemDataRole.UserRole)
            if task is None:
                return
            self._open_in_side(task)
            if column > 0 and self.action.findData("schedule") >= 0:
                self.action.setCurrentIndex(self.action.findData("schedule"))
                self.run_action()

    def _open_in_side(self, task):
        self.views.setCurrentWidget(self.timeline_page)
        person = task["current_performer_id"]
        row = next((i for i, entry in enumerate(self.report["employees"]) if entry["id"] == person), None)
        if row is not None:
            first, last = self._period
            dates = (_local_day(event["at"]) for event in task["events"])
            planned = task["planned_finish"] or task["planned_start"]
            day = max((date for date in dates if first <= date <= last), default=None)
            if day is None and planned:
                day = _local_day(planned)
            if day and not first <= day <= last:
                day = None
            col = first.daysTo(day) + 1 if day else 0
            self.timeline.setCurrentCell(row, col)
            self._select_cell(row, col)
            for index in range(self.tasks.count()):
                if self._task_id(self.tasks.item(index)) == self._identity(task):
                    self.tasks.setCurrentRow(index)
                    return
        self.timeline.setCurrentCell(-1, -1)
        self._key = None
        self.selection.setText(task["project_name"])
        self._fill_tasks([task], self._identity(task))

    def run_action(self):
        item = self.tasks.currentItem()
        operation = self.action.currentData()
        if item is None or operation is None:
            return
        task = item.data(Qt.ItemDataRole.UserRole)
        if operation == "link":
            available = {}
            self._run(
                lambda: self.server.department_execution_choices(task["project_id"]),
                available.update,
                after_success=lambda: self._confirm_action(task, operation, available),
            )
        else:
            self._confirm_action(task, operation)

    def _confirm_action(self, task, operation, choices=None):
        dialog = DepartmentTaskActionDialog(
            self, task, operation, self.report["members"], choices, can_mention=not self.personal,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            payload, key = dialog.payload(), str(uuid4())
            if not self.personal:
                self._pending_selection = self._identity(task)
            self._mutation(lambda: self.server.department_task_command(payload, idempotency_key=key))

    def edit_capacity(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Доступные часы")
        form = QFormLayout(dialog)
        employee = QComboBox()
        for person in self.report["members"]:
            employee.addItem(person["name"], person)
        form.addRow("Сотрудник", employee)
        known = QCheckBox("Могу указать доступное время")
        hours = QDoubleSpinBox()
        hours.setRange(0, 24)
        hours.setSuffix(" ч")
        known.toggled.connect(hours.setEnabled)
        form.addRow(known, hours)
        form.addRow(QLabel("На каждый рабочий день с понедельника по пятницу."))

        def selected():
            value = employee.currentData().get("capacity_hours")
            known.setChecked(value is not None)
            hours.setEnabled(known.isChecked())
            hours.setValue(value if value is not None else 8)

        employee.currentIndexChanged.connect(selected)
        selected()
        dialog_buttons(dialog, form, "Сохранить")
        if dialog.exec() == QDialog.DialogCode.Accepted:
            identifier = employee.currentData()["id"]
            value = hours.value() if known.isChecked() else None
            self._mutation(lambda: self.server.department_set_capacity(identifier, value))

    def _mutation(self, call):
        def saved(_result):
            self.status.setText("Сохранено на сервере.")

        self._run(
            call, saved, lambda error: self.status.setText(f"Не удалось сохранить: {error}"), after_success=self.refresh
        )

    def _preview_overdue(self):
        preview = {}

        def loaded(value):
            preview.update(value)

        self._run(self.server.department_preview_overdue, loaded, after_success=lambda: self._show_overdue(preview))

    def _show_overdue(self, preview):
        dialog = QDialog(self)
        dialog.setWindowTitle("Просроченные задачи отдела без проекта")
        dialog.resize(620, 430)
        form = QFormLayout(dialog)
        tasks = QListWidget()
        labels = {"overdue": "Повысить приоритет", "no_due": "Срок не указан",
                  "not_due": "Срок не наступил", "already_urgent": "Уже срочная"}
        ordered = sorted(preview["tasks"], key=lambda row: row["status"] != "overdue")
        for row in ordered:
            detail = labels[row["status"]]
            if row["status"] == "overdue" and row.get("reason") == "assignment":
                detail += " за просрочку назначения"
            tasks.addItem(f"{row['title']} · {detail}")
        form.addRow(tasks)
        changed = sum(row["status"] == "overdue" for row in ordered)
        form.addRow(QLabel(f"Станут срочными {changed} из {len(ordered)} задач"))
        buttons = dialog_buttons(dialog, form, "Повысить приоритет")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(changed > 0)
        if self.can_edit_roster and hasattr(self.server, "department_set_overdue_automatic"):
            enabled = preview.get("automatic", False)
            policy = buttons.addButton(
                "Выключить автопроверку" if enabled else "Включить автопроверку",
                QDialogButtonBox.ButtonRole.ActionRole,
            )
            policy.clicked.connect(dialog.reject)
            policy.clicked.connect(lambda: self._mutation(
                lambda: self.server.department_set_overdue_automatic(not enabled),
            ))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            key = str(uuid4())
            self._mutation(lambda: self.server.department_escalate_overdue(preview, idempotency_key=key))
        dialog.deleteLater()

    def edit_roster(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Состав отдела")
        layout = QFormLayout(dialog)
        action = QComboBox()
        action.addItem("Добавить сотрудника", True)
        action.addItem("Исключить сотрудника", False)
        person = QComboBox()
        person.setObjectName("departmentMemberChoice")
        layout.addRow("Действие", action)
        layout.addRow("Сотрудник", person)
        buttons = dialog_buttons(dialog, layout, "Сохранить")

        def populate():
            person.clear()
            for employee in self.report["candidates" if action.currentData() else "members"]:
                person.addItem(employee["name"], employee["id"])
            buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(person.count()))

        action.currentIndexChanged.connect(populate)
        populate()
        if dialog.exec() == QDialog.DialogCode.Accepted:
            identifier, included = person.currentData(), action.currentData()
            self._mutation(lambda: self.server.department_set_member(identifier, included))

    def add_task(self):
        dialog = NewDepartmentTaskDialog(self, self.report)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            payload, key = dialog.payload(), str(uuid4())
            self._mutation(lambda: self.server.department_add_task(payload, idempotency_key=key))


class DepartmentTaskDialog(QDialog):
    """Read-only task card loaded by its permanent reference, outside timeline filters."""

    def __init__(self, server, reference: DepartmentTaskReference, parent=None, *, background_workers=None):
        super().__init__(parent)
        self.server = server
        self.reference = reference
        self._background_workers = background_workers
        self._worker = None
        self.setWindowTitle("Задача отдела")
        self.resize(650, 550)
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.details = QTextBrowser()
        self.details.setObjectName("departmentLinkedTaskDetails")
        layout.addWidget(self.details)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.refresh_button = _secondary_button("Обновить")
        self.copy_button = _secondary_button("Копировать ссылку")
        self.buttons.addButton(self.refresh_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.copy_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.rejected.connect(self.reject)
        self.refresh_button.clicked.connect(self.refresh)
        self.copy_button.clicked.connect(lambda: QApplication.clipboard().setText(str(self.reference)))
        layout.addWidget(self.buttons)
        self.refresh()

    def refresh(self) -> None:
        if self._worker is not None:
            return
        self.details.clear()
        self.status.setText("Загрузка задачи…")
        self.buttons.setEnabled(False)
        worker = _BackgroundCallThread(lambda: self.server.department_get_task(self.reference.item_id), parent=self)
        self._worker = worker
        if self._background_workers is not None:
            self._background_workers.add(worker)

        def loaded(task):
            if task["item_id"] != self.reference.item_id or task["project_id"] is not None:
                self.status.setText("Сервер вернул другую задачу. Обновите карточку.")
                return
            lines = [task["title"], self.reference.short_label, _STATES[task["state"]]]
            if task.get("archived"):
                lines.append("В архиве")
            if task.get("kind"):
                lines.append(work_kind_label(task["kind"], lambda ru, _en: ru))
            if task.get("description"):
                lines += ["", task["description"]]
            for field, label in (("planned_start", "Плановое начало"), ("planned_finish", "Плановый срок")):
                if task.get(field):
                    lines.append(f"{label}: {_stamp(datetime.fromisoformat(task[field]))}")
            lines.append(f"Учтено всего: {task['reported_effort_hours']:g} ч")
            if task.get("blocking_reason"):
                lines.append(f"Причина блокировки: {task['blocking_reason']}")
            lines += ["", "История задачи"]
            for change in task["changes"]:
                at = datetime.fromisoformat(change.get("effective_at") or change["at"])
                operation = change.get("department_action") or change["operation"]
                if change.get("department_completed"):
                    operation = "manual_completed"
                lines.append(f"{_stamp(at)} · {_EVENTS.get(operation, 'Изменена задача')}")
                if change.get("actor_name"):
                    lines.append(f"Записал: {change['actor_name']}")
                for field in ("department_note", "department_comment", "transition_reason"):
                    if change.get(field):
                        lines.append(change[field])
            self.details.setPlainText("\n".join(lines))
            self.status.setText("Карточка задачи · вся история")

        def finished():
            if self._background_workers is not None:
                self._background_workers.discard(worker)
            self._worker = None
            self.buttons.setEnabled(True)

        worker.succeeded.connect(loaded)
        worker.failed.connect(lambda message: self.status.setText(f"Не удалось открыть задачу: {message}"))
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def reject(self) -> None:
        if self._worker is None:
            super().reject()

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)


def _local_day(value: str) -> QDate:
    day = datetime.fromisoformat(value).astimezone().date()
    return QDate(day.year, day.month, day.day)


def _linked_state(value: str) -> str:
    return {
        "issued": "Выдано",
        "in_progress": "В работе",
        "running": "В работе",
        "returned": "Возвращено",
        "completed": "Завершено",
        "succeeded": "Завершено",
        "accepted": "Принято",
        "cancelled": "Отменено",
        "failed": "Ошибка",
        "queued": "В очереди",
        "awaiting_acceptance": "На приёмке",
        "changes_requested": "На доработке",
        "partial": "Частично выполнено",
    }.get(value, "Состояние уточняется")


def install_personal_department(page, project_work, service, workers, *, open_work_planning):
    tabs = QTabWidget()
    tabs.setObjectName("myWorkSections")
    tabs.setTabBarAutoHide(True)
    tabs.open_project_task = lambda project_id, plan_id, item_id: open_work_planning(
        reference=WorkReference(project_id, plan_id, item_id)
    )
    tabs.addTab(project_work, "Задания Kraken")
    page.set_content(tabs)
    refresh_personal_department(page, service, workers)


def refresh_personal_department(page, service, workers):
    from kraken_hub.presentation.qt.parts.my_work_panel import _load_on_first_show

    tabs = page.findChild(QTabWidget, "myWorkSections") if page is not None else None
    if tabs is None:
        return
    remote = getattr(service, "remote", None)
    previous = tabs.widget(1)
    if previous is not None:
        if previous.matches_account(remote):
            return
        tabs.removeTab(1)
        previous.hide()
        previous.retire()
    if callable(getattr(remote, "department_my_tasks", None)):
        panel = DepartmentPanel(remote, workers, personal=True)
        panel.projectWorkRequested.connect(tabs.open_project_task)
        _load_on_first_show(panel, panel.refresh)
        tabs.addTab(panel, "Задачи отдела")
