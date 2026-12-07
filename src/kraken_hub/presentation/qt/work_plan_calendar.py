"""Read-only local-date calendar for the board's already filtered work rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime

from PyQt6.QtCore import QDate, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QTextCharFormat
from PyQt6.QtWidgets import QCalendarWidget, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

_STATES = {
    "planned": ("Запланировано", "Planned"),
    "running": ("В работе", "Running"),
    "blocked": ("Заблокировано", "Blocked"),
    "in_review": ("На приёмке", "In review"),
    "accepted": ("Принято", "Accepted"),
    "cancelled": ("Отменено", "Cancelled"),
}


def _local_date(value: object) -> date:
    if isinstance(value, str):
        value = date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value)
    if isinstance(value, datetime):
        return value.astimezone().date()
    if isinstance(value, date):
        return value
    raise ValueError("Calendar dates must be ISO dates or datetimes")


def _qdate(value: date) -> QDate:
    return QDate(value.year, value.month, value.day)


class WorkPlanCalendarWidget(QWidget):
    taskActivated = pyqtSignal(dict)

    def __init__(self, parent: QWidget | None = None, *, language: str = "Русский") -> None:
        super().__init__(parent)
        self.language = language
        self._rows: list[dict] = []
        self._intervals: list[tuple[int, date, date]] = []
        self._performer_names: Mapping[str, str] = {}
        self._marked_dates: list[QDate] = []
        root = QHBoxLayout(self)
        self.calendar = QCalendarWidget()
        self.calendar.setObjectName("workPlanCalendar")
        self.calendar.setVerticalHeaderFormat(QCalendarWidget.VerticalHeaderFormat.NoVerticalHeader)
        root.addWidget(self.calendar)
        side = QVBoxLayout()
        root.addLayout(side, 1)
        self.day = QLabel()
        self.day.setTextFormat(Qt.TextFormat.PlainText)
        side.addWidget(self.day)
        self.tasks = QListWidget()
        self.tasks.setObjectName("workPlanCalendarTasks")
        self.tasks.setWordWrap(True)
        side.addWidget(self.tasks, 1)
        self.empty = QLabel(self._t("На выбранный день задач нет", "No work scheduled for this day"))
        self.empty.setWordWrap(True)
        side.addWidget(self.empty)
        self.undated = QLabel()
        self.undated.setWordWrap(True)
        side.addWidget(self.undated)
        hint = QLabel(
            self._t("Откройте задачу двойным щелчком или Enter", "Double-click a task or press Enter to open")
        )
        hint.setWordWrap(True)
        side.addWidget(hint)
        self.calendar.selectionChanged.connect(self._show_day)
        self.calendar.currentPageChanged.connect(self._mark_days)
        self.tasks.itemActivated.connect(self._activate)
        self._show_day()

    def _t(self, ru: str, en: str) -> str:
        return en if self.language == "English" else ru

    def set_rows(
        self,
        rows: Iterable[dict],
        *,
        start: str | date,
        end: str | date,
        performer_names: Mapping[str, str] | None = None,
    ) -> None:
        first, last = _local_date(start), _local_date(end)
        if last < first:
            raise ValueError("Calendar scope end cannot precede its start")
        new_rows = list(rows)
        intervals = []
        for index, row in enumerate(new_rows):
            begin, finish = row.get("planned_start"), row.get("planned_finish")
            if begin is None and finish is None:
                continue
            left = _local_date(begin if begin is not None else finish)
            right = _local_date(finish if finish is not None else begin)
            if right < left:
                raise ValueError("Task planned finish cannot precede its start")
            intervals.append((index, left, right))
        self._rows, self._intervals = new_rows, intervals
        self._performer_names = performer_names or {}
        selected = self.calendar.selectedDate()
        self.calendar.blockSignals(True)
        self.calendar.setDateRange(_qdate(first), _qdate(last))
        self.calendar.setSelectedDate(max(_qdate(first), min(selected, _qdate(last))))
        self.calendar.blockSignals(False)
        undated = len(new_rows) - len(intervals)
        self.undated.setText(self._t(f"Без плановых дат: {undated}", f"Without planned dates: {undated}"))
        self.undated.setVisible(undated > 0)
        self._mark_days()
        self._show_day()

    def _show_day(self) -> None:
        selected = self.calendar.selectedDate().toPyDate()
        self.day.setText(self.calendar.selectedDate().toString("dd.MM.yyyy"))
        self.tasks.clear()
        for index, begin, finish in self._intervals:
            if not begin <= selected <= finish:
                continue
            row = self._rows[index]
            endpoints = []
            if row.get("planned_start") is not None and begin == selected:
                endpoints.append(self._t("Начало", "Start"))
            if row.get("planned_finish") is not None and finish == selected:
                endpoints.append(self._t("Срок", "Due"))
            state = str(row["state"])
            labels = [self._t(*_STATES[state]) if state in _STATES else state, *endpoints]
            name = self._performer_names.get(str(row.get("performer_id")))
            if name:
                labels.append(name)
            item = QListWidgetItem(f"{row['title']}\n{' · '.join(labels)}")
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.tasks.addItem(item)
        self.empty.setVisible(self.tasks.count() == 0)

    def _mark_days(self) -> None:
        for marked in self._marked_dates:
            self.calendar.setDateTextFormat(marked, QTextCharFormat())
        self._marked_dates.clear()
        first = QDate(self.calendar.yearShown(), self.calendar.monthShown(), 1)
        style = QTextCharFormat()
        style.setFontWeight(QFont.Weight.Bold)
        # Only the visible month is formatted; long report periods remain bounded.
        for day in range(1, first.daysInMonth() + 1):
            current = QDate(first.year(), first.month(), day)
            if not self.calendar.minimumDate() <= current <= self.calendar.maximumDate():
                continue
            value = current.toPyDate()
            if any(begin <= value <= finish for _, begin, finish in self._intervals):
                self.calendar.setDateTextFormat(current, style)
                self._marked_dates.append(current)

    def _activate(self, item: QListWidgetItem) -> None:
        self.taskActivated.emit(self._rows[item.data(Qt.ItemDataRole.UserRole)])
