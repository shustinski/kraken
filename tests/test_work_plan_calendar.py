from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from PyQt6.QtCore import QDate, Qt


def row(title, start=None, finish=None):
    return {
        "item_id": str(uuid4()),
        "plan_id": str(uuid4()),
        "title": title,
        "planned_start": start,
        "planned_finish": finish,
        "state": "planned",
        "performer_id": None,
    }


def create_widget(qtbot, rows, **kwargs):
    from kraken_hub.presentation.qt.work_plan_calendar import WorkPlanCalendarWidget

    widget = WorkPlanCalendarWidget()
    qtbot.addWidget(widget)
    widget.set_rows(rows, start="2030-01-10", end="2030-01-20", **kwargs)
    widget.show()
    return widget


def titles(widget):
    return [widget.tasks.item(index).text().split("\n")[0] for index in range(widget.tasks.count())]


def test_calendar_shows_inclusive_overlap_and_single_endpoints(qtbot):
    rows = [
        row("Spanning", "2030-01-10", "2030-01-15"),
        row("Starts today", "2030-01-12", None),
        row("Due today", None, "2030-01-12"),
        row("Same day", "2030-01-12", "2030-01-12"),
        row("Another day", "2030-01-13", "2030-01-13"),
        row("Unscheduled"),
    ]
    widget = create_widget(qtbot, rows)
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    assert titles(widget) == ["Spanning", "Starts today", "Due today", "Same day"]
    assert "Начало" in widget.tasks.item(1).text()
    assert "Срок" in widget.tasks.item(2).text()
    assert "1" in widget.undated.text()
    widget.calendar.setSelectedDate(QDate(2030, 1, 15))
    assert titles(widget) == ["Spanning"]
    widget.calendar.setSelectedDate(QDate(2030, 1, 16))
    assert widget.tasks.count() == 0
    assert not widget.empty.isHidden()


def test_calendar_preserves_date_and_clamps_to_report_scope(qtbot):
    widget = create_widget(qtbot, [row("Whole period", "2029-12-01", "2030-03-01")])
    assert widget.calendar.minimumDate() == QDate(2030, 1, 10)
    assert widget.calendar.maximumDate() == QDate(2030, 1, 20)
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    widget.set_rows([row("Replacement", "2030-01-12", "2030-01-12")], start=date(2030, 1, 10), end=date(2030, 1, 20))
    assert widget.calendar.selectedDate() == QDate(2030, 1, 12)
    assert titles(widget) == ["Replacement"]
    widget.set_rows([], start="2030-02-01", end="2030-02-05")
    assert widget.calendar.selectedDate() == QDate(2030, 2, 1)
    assert widget.tasks.count() == 0
    assert not widget.empty.isHidden()


def test_calendar_converts_utc_endpoint_to_local_day(qtbot):
    local_midnight = datetime(2030, 1, 12, 0, 5).astimezone()
    utc_endpoint = local_midnight.astimezone(UTC).isoformat()
    widget = create_widget(qtbot, [row("Local day", utc_endpoint, utc_endpoint)])
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    assert titles(widget) == ["Local day"]
    widget.calendar.setSelectedDate(QDate(2030, 1, 11))
    assert widget.tasks.count() == 0


def test_calendar_activation_emits_exact_original_row_and_no_mutation(qtbot):
    target = row("Exact work", "2030-01-12", "2030-01-14")
    target["description"] = "Preserved extra data"
    original = dict(target)
    widget = create_widget(qtbot, [row("Outside", "2030-01-15", "2030-01-15"), target])
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    widget.tasks.setCurrentRow(0)
    widget.tasks.setFocus()
    with qtbot.waitSignal(widget.taskActivated) as emitted:
        qtbot.keyClick(widget.tasks, Qt.Key.Key_Return)
    assert emitted.args[0] is target
    assert target == original


def test_calendar_double_click_opens_exact_task(qtbot):
    target = row("Double click", "2030-01-12")
    widget = create_widget(qtbot, [target])
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    position = widget.tasks.visualItemRect(widget.tasks.item(0)).center()
    qtbot.mouseClick(widget.tasks.viewport(), Qt.MouseButton.LeftButton, pos=position)
    with qtbot.waitSignal(widget.taskActivated) as emitted:
        qtbot.mouseDClick(widget.tasks.viewport(), Qt.MouseButton.LeftButton, pos=position)
    assert emitted.args[0] is target


def test_calendar_refresh_replaces_prior_filter_rows(qtbot):
    first, second = row("First", "2030-01-12"), row("Second", "2030-01-12")
    widget = create_widget(qtbot, [first, second])
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    widget.set_rows([second], start="2030-01-10", end="2030-01-20")
    assert titles(widget) == ["Second"]
    with qtbot.waitSignal(widget.taskActivated) as emitted:
        widget.tasks.itemActivated.emit(widget.tasks.item(0))
    assert emitted.args[0] is second


def test_calendar_uses_performer_names_and_marks_days_with_work(qtbot):
    target = row("Assigned", "2030-01-12", "2030-01-14")
    target["performer_id"] = str(uuid4())
    widget = create_widget(qtbot, [target], performer_names={target["performer_id"]: "Ирина"})
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    assert "Ирина" in widget.tasks.item(0).text()
    assert target["performer_id"] not in widget.tasks.item(0).text()
    assert widget.calendar.dateTextFormat(QDate(2030, 1, 13)).font().bold()
    assert not widget.calendar.dateTextFormat(QDate(2030, 1, 15)).font().bold()
    widget.set_rows([], start="2030-01-10", end="2030-01-20")
    assert not widget.calendar.dateTextFormat(QDate(2030, 1, 13)).font().bold()


@pytest.mark.parametrize(
    "replacement,start,end",
    [
        ([row("Invalid date", "unparseable")], "2030-01-10", "2030-01-20"),
        ([row("Reversed task", "2030-01-15", "2030-01-12")], "2030-01-10", "2030-01-20"),
        ([], "2030-01-20", "2030-01-10"),
    ],
)
def test_calendar_rejects_invalid_dates_without_partial_replacement(qtbot, replacement, start, end):
    widget = create_widget(qtbot, [row("Keep original", "2030-01-12")])
    widget.calendar.setSelectedDate(QDate(2030, 1, 12))
    with pytest.raises(ValueError):
        widget.set_rows(replacement, start=start, end=end)
    assert titles(widget) == ["Keep original"]
    assert widget.calendar.minimumDate() == QDate(2030, 1, 10)


def test_calendar_marks_new_month_after_navigation(qtbot):
    widget = create_widget(qtbot, [])
    widget.set_rows([row("February", "2030-02-03", "2030-02-04")], start="2030-01-01", end="2030-02-28")
    widget.calendar.setCurrentPage(2030, 2)
    assert widget.calendar.dateTextFormat(QDate(2030, 2, 3)).font().bold()
    widget.calendar.setSelectedDate(QDate(2030, 2, 4))
    assert titles(widget) == ["February"]
