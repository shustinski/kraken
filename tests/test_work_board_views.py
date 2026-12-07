from datetime import UTC, datetime

from PyQt6.QtCore import QDate, QDateTime, Qt
from PyQt6.QtWidgets import QInputDialog

from kraken_hub.presentation.qt.work_plan_board import WorkPlanBoardWidget
from tests.test_work_plan_board import setup_board, wait_board


def test_saved_board_view_restores_period_and_filters(qtbot, tmp_path, monkeypatch):
    widget, local, principal, project, *_rest, settings = setup_board(qtbot, tmp_path)
    start = QDateTime.currentDateTime().addDays(-9)
    end = QDateTime.currentDateTime().addDays(-2)
    widget.start.setDateTime(start)
    widget.end.setDateTime(end)
    widget.states.setCurrentIndex(widget.states.findData("blocked"))
    wait_board(qtbot, widget)
    widget.search.setText("microscope")
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: ("Harbor", True))
    widget.save_view.click()

    widget.search.clear()
    widget.start.setDateTime(QDateTime.currentDateTime().addDays(-20))
    widget.states.setCurrentIndex(0)
    wait_board(qtbot, widget)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: ("Harbor", True))
    widget.open_view.click()
    wait_board(qtbot, widget)
    assert widget.start.dateTime().toSecsSinceEpoch() == start.toSecsSinceEpoch()
    assert widget.end.dateTime().toSecsSinceEpoch() == end.toSecsSinceEpoch()
    assert widget.report["filters"]["states"] == ["blocked"]
    assert widget.search.text() == "microscope"
    widget.close()

    reopened = WorkPlanBoardWidget(local, principal, project.id, settings=settings)
    qtbot.addWidget(reopened)
    reopened.show()
    wait_board(qtbot, reopened)
    assert reopened.start.dateTime().toSecsSinceEpoch() == start.toSecsSinceEpoch()
    assert reopened.end.dateTime().toSecsSinceEpoch() == end.toSecsSinceEpoch()
    assert reopened.report["filters"]["states"] == ["blocked"]


def test_flat_list_respects_search_and_opens_exact_task(qtbot, tmp_path):
    widget, _, _, _, _, _, plan, _, second, _ = setup_board(qtbot, tmp_path)
    widget.tabs.setCurrentWidget(widget.list_view)
    assert widget.work_list.rowCount() == 2
    widget.search.setText("microscope")
    assert widget.work_list.rowCount() == 1
    widget.work_list.selectRow(0)
    with qtbot.waitSignal(widget.workItemActivated) as signal:
        qtbot.mouseClick(widget.open_list_item, Qt.MouseButton.LeftButton)
    assert signal.args == [plan.id, second]


def test_calendar_uses_the_same_search_and_opens_the_selected_task(qtbot, tmp_path):
    widget, local, principal, project, _, _, plan, _, second, _ = setup_board(qtbot, tmp_path)
    time = datetime.now(UTC).isoformat()
    local.mutate_work_plan(
        project_id=project.id, principal=principal, plan_id=plan.id, operation="revise_item",
        arguments={"item_id": second, "estimate": {"planned_start": time, "planned_finish": time}},
        expected_revision=plan.revision, idempotency_key="schedule-microscope",
    )
    widget.refresh()
    wait_board(qtbot, widget)
    widget.tabs.setCurrentWidget(widget.work_calendar)
    widget.work_calendar.calendar.setSelectedDate(QDate.currentDate())
    assert widget.work_calendar.tasks.count() == 1
    widget.search.setText("does not match")
    assert widget.work_calendar.tasks.count() == 0
    widget.search.setText("microscope")
    assert widget.work_calendar.tasks.count() == 1
    with qtbot.waitSignal(widget.workItemActivated) as signal:
        widget.work_calendar.tasks.itemActivated.emit(widget.work_calendar.tasks.item(0))
    assert signal.args == [plan.id, second]
