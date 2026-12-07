from threading import Event

import pytest
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QApplication, QFileDialog, QPushButton

from kraken_hub.presentation.qt.work_plan_board import WorkPlanBoardDialog, WorkPlanBoardWidget
from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
from kraken_manager.domain.work_reference import WorkReference
from tests.test_work_plan_analytics_integration import seed_plan
from tests.test_work_planning_integration import setup_project


def wait_board(qtbot, board):
    qtbot.waitUntil(lambda: board._worker is None, timeout=15000)
    assert board.report is not None, board.status.text()


def setup_board(qtbot, tmp_path, language="English"):
    local, principal, project, layer, performer = setup_project(tmp_path)
    plan, first, second, before, revision = seed_plan(local, principal, project, layer, performer)
    settings = QSettings(str(tmp_path / "board.ini"), QSettings.Format.IniFormat)
    widget = WorkPlanBoardWidget(local, principal, project.id, language=language, settings=settings)
    qtbot.addWidget(widget)
    widget.resize(1250, 900)
    widget.show()
    wait_board(qtbot, widget)
    return widget, local, principal, project, layer, performer, plan, first, second, settings


def test_shown_board_has_named_filters_hierarchy_events_metrics_and_task_drilldown(qtbot, tmp_path):
    widget, local, principal, project, layer, performer, plan, first, second, settings = setup_board(qtbot, tmp_path)
    assert widget.isVisible()
    assert widget.columns["accepted"].count() == widget.columns["blocked"].count() == 1
    assert widget.layers.findText(layer.name) >= 0
    assert widget.performers.findText(performer.name) >= 0
    assert widget.hierarchy.topLevelItemCount() == 2
    assert not widget.details.isVisible()
    column = widget.columns["blocked"]
    qtbot.mouseClick(column.viewport(), Qt.MouseButton.LeftButton, pos=column.visualItemRect(column.item(0)).center())
    assert "Awaiting microscope" in widget.details.toPlainText()
    assert performer.name in widget.details.toPlainText()
    assert widget.changes.rowCount() >= 2
    assert widget.details.isVisible()
    summary = widget.details.toPlainText()
    assert summary.index("Performer:") < summary.index("Due:") < summary.index("Blocking reason:") < summary.index("Number:")
    assert not widget.changes.isVisible()
    widget.detail_tabs.setCurrentWidget(widget.changes)
    assert widget.changes.isVisible()
    widget.detail_tabs.setCurrentWidget(widget.details)
    assert (
        widget.details.mapToGlobal(widget.details.rect().topLeft()).x()
        > column.mapToGlobal(column.rect().topLeft()).x()
    )
    with qtbot.waitSignal(widget.workItemActivated, timeout=2000) as signal:
        qtbot.mouseClick(widget.open_button, Qt.MouseButton.LeftButton)
    assert signal.args == [plan.id, second]
    reference = WorkReference(project.id, plan.id, second)
    qtbot.mouseClick(widget.copy_link_button, Qt.MouseButton.LeftButton)
    assert QApplication.clipboard().text() == str(reference)
    widget.search.setText(reference.short_label)
    assert widget.columns["blocked"].count() == 1 and widget.columns["accepted"].count() == 0
    widget.search.clear()
    metric_row = next(
        r
        for r in range(widget.metrics.rowCount())
        if widget.metrics.item(r, 0).data(Qt.ItemDataRole.UserRole) == "readiness_fraction"
    )
    widget.tabs.setCurrentIndex(3)
    rect = widget.metrics.visualItemRect(widget.metrics.item(metric_row, 0))
    qtbot.mouseClick(widget.metrics.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    qtbot.mouseClick(widget.metric_drilldown_button, Qt.MouseButton.LeftButton)
    assert widget.tabs.currentIndex() == 0
    assert widget.columns["accepted"].count() == 1 and widget.columns["blocked"].count() == 0
    qtbot.mouseClick(widget.clear_drilldown, Qt.MouseButton.LeftButton)
    assert widget.columns["blocked"].count() == 1
    hours_row = next(
        r for r in range(widget.metrics.rowCount())
        if widget.metrics.item(r, 0).data(Qt.ItemDataRole.UserRole) == "effort_hours_in_period"
    )
    scope = [widget.report[key] for key in ("project_id", "start", "end", "as_of")]
    widget._metric_selected(hours_row, 0)
    assert widget.columns["accepted"].count() == 1 and widget.columns["blocked"].count() == 0
    assert widget._drilldown == {(plan.id, first)}
    assert [widget.report[key] for key in ("project_id", "start", "end", "as_of")] == scope
    qtbot.mouseClick(widget.clear_drilldown, Qt.MouseButton.LeftButton)
    widget.filters_button.setChecked(True)
    widget.states.setCurrentIndex(widget.states.findData("blocked"))
    wait_board(qtbot, widget)
    assert widget.report["state_counts"] == {"blocked": 1}
    assert widget.columns["accepted"].count() == 0
    widget.search.setText("microscope")
    assert widget.columns["blocked"].count() == 1
    widget.close()
    reopened = WorkPlanBoardWidget(local, principal, project.id, settings=settings, language="English")
    qtbot.addWidget(reopened)
    reopened.show()
    wait_board(qtbot, reopened)
    assert reopened.states.currentData() == "blocked"
    assert reopened.search.text() == "microscope"
    assert reopened.report["state_counts"] == {"blocked": 1}
    reopened.close()


def test_board_reads_filter_catalogs_only_when_expanded(qtbot, tmp_path, monkeypatch):
    local, principal, project, _, _ = setup_project(tmp_path)
    calls = []
    for name in ("list_layers", "list_performers"):
        original = getattr(local, name)

        def traced(*args, method=original, key=name, **kwargs):
            calls.append(key)
            return method(*args, **kwargs)

        monkeypatch.setattr(local, name, traced)
    settings = QSettings(str(tmp_path / "board.ini"), QSettings.Format.IniFormat)
    board = WorkPlanBoardWidget(local, principal, project.id, settings=settings)
    qtbot.addWidget(board)
    board.show()
    wait_board(qtbot, board)
    assert calls == []
    board.filters_button.setChecked(True)
    wait_board(qtbot, board)
    assert sorted(calls) == ["list_layers", "list_performers"]
    board.filters_button.setChecked(False)
    board.filters_button.setChecked(True)
    assert len(calls) == 2


def test_empty_project_has_next_step_instead_of_empty_board(qtbot, tmp_path, qapp, monkeypatch):
    from kraken_core.theme import THEME_DARK, shared_theme_stylesheet
    from kraken_hub.presentation.qt.work_plan_board import install_works_page
    from kraken_manager.presentation.qt.shell import ProjectManagerShell

    local, principal, project, layer, performer = setup_project(tmp_path)
    settings = QSettings(str(tmp_path / "board.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr("kraken_hub.presentation.qt.work_plan_board.QSettings", lambda *_: settings)
    shell = ProjectManagerShell()
    shell.setStyleSheet(shared_theme_stylesheet(THEME_DARK))
    qtbot.addWidget(shell)
    workers = set()
    install_works_page(shell, local, principal, workers)
    shell.show()
    widget = shell.page("works").findChild(WorkPlanBoardWidget)
    assert widget.report is None
    qtbot.mouseClick(shell.rail_actions["works"], Qt.MouseButton.LeftButton)
    wait_board(qtbot, widget)
    assert widget.empty_message.isVisible()
    assert widget.empty_message.text() == "В проекте пока нет планов работ"
    assert not widget.columns["planned"].isVisible()
    assert not widget.details.isVisible()
    assert shell.grab().save(str(tmp_path / "works-empty.png"))
    with qtbot.waitSignal(widget.workPlansRequested, timeout=2000) as signal:
        qtbot.mouseClick(widget.empty_action, Qt.MouseButton.LeftButton)
    assert signal.args == [str(project.id)]
    dialog = shell.findChild(WorkPlanningDialog)
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=10000)
    assert dialog.isVisible() and not dialog.plans.count()
    plan, _, blocked, _, _ = seed_plan(local, principal, project, layer, performer)
    dialog.close()
    qtbot.waitUntil(lambda: not workers and widget.columns["blocked"].count() == 1, timeout=15000)
    column = widget.columns["blocked"]
    qtbot.mouseClick(column.viewport(), Qt.MouseButton.LeftButton, pos=column.visualItemRect(column.item(0)).center())
    assert widget.detail_panel.isVisible() and "Awaiting microscope" in widget.details.toPlainText()
    qtbot.waitUntil(lambda: widget.detail_panel.width() >= widget.detail_panel.minimumWidth())
    qapp.processEvents()
    assert shell.grab().save(str(tmp_path / "works-card.png"))
    qtbot.mouseClick(widget.open_button, Qt.MouseButton.LeftButton)
    dialog = shell.findChild(WorkPlanningDialog)
    qtbot.waitUntil(lambda: not workers and dialog.selected_item() is not None, timeout=10000)
    assert dialog.plan.id == plan.id and dialog.selected_item().id == blocked
    dialog.close()
    qtbot.waitUntil(lambda: not workers, timeout=15000)
    widget.filters_button.setChecked(True)
    widget.search.setText("no matching work")
    assert widget.empty_message.text() == "По выбранным фильтрам работ нет"
    qtbot.mouseClick(widget.empty_action, Qt.MouseButton.LeftButton)
    wait_board(qtbot, widget)
    assert widget.columns["blocked"].count() == 1
    assert not widget.detail_panel.isVisible()


def test_board_capacity_and_xlsx_export_use_real_services_in_background(qtbot, tmp_path, monkeypatch):
    from openpyxl import load_workbook

    widget, local, principal, project, layer, performer, plan, first, second, settings = setup_board(qtbot, tmp_path)
    widget.capacity_performer.setCurrentIndex(widget.capacity_performer.findData(performer.id))
    widget.capacity.setValue(6)
    qtbot.mouseClick(widget.set_capacity, Qt.MouseButton.LeftButton)
    wait_board(qtbot, widget)
    assert widget.report["workload"][0]["capacity_hours_per_calendar_day"] == 6
    assert "Unknown" in widget.forecast.text()
    report = widget.report
    widget.capacity.setValue(9)
    qtbot.mouseClick(widget.preview_capacity, Qt.MouseButton.LeftButton)
    wait_board(qtbot, widget)
    assert widget.report is report
    assert widget._capacity_preferences()[performer.id] == 6
    assert "9" in widget.scenario.text() and "Unknown" in widget.scenario.text()
    output = tmp_path / "board.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(output), "XLSX"))
    widget.findChild(QPushButton, "workBoardExport").menu().actions()[1].trigger()
    wait_board(qtbot, widget)
    assert output.is_file()
    workbook = load_workbook(output, read_only=True, data_only=False)
    try:
        assert "Baselines" in workbook.sheetnames and "History" in workbook.sheetnames
        assert not any(cell.data_type == "f" for sheet in workbook for row in sheet for cell in row)
    finally:
        workbook.close()
    widget.close()


def test_planning_dialog_board_card_opens_exact_existing_task(qtbot, tmp_path):
    local, principal, project, layer, performer = setup_project(tmp_path)
    plan, first, second, before, revision = seed_plan(local, principal, project, layer, performer)
    dialog = WorkPlanningDialog(local, principal, project.id, language="English")
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=10000)
    qtbot.mouseClick(dialog.board_button, Qt.MouseButton.LeftButton)
    board_dialog = dialog._board_dialog
    qtbot.addWidget(board_dialog)
    wait_board(qtbot, board_dialog.board)
    column = board_dialog.board.columns["blocked"]
    qtbot.mouseClick(column.viewport(), Qt.MouseButton.LeftButton, pos=column.visualItemRect(column.item(0)).center())
    qtbot.mouseClick(board_dialog.board.open_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: dialog._worker is None and dialog.selected_item() is not None and dialog.selected_item().id == second,
        timeout=10000,
    )
    assert dialog.plan.id == plan.id and dialog.selected_item().state == "blocked"
    board_dialog.close()
    dialog.close()


def test_board_close_waits_for_running_read_and_keeps_worker_registered(qtbot, tmp_path):
    local, principal, project, layer, performer = setup_project(tmp_path)
    entered, release = Event(), Event()

    class SlowService:
        def __getattr__(self, name):
            return getattr(local, name)

        def work_plan_analytics(self, *args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Test release was not signalled")
            return local.work_plan_analytics(*args, **kwargs)

    workers = set()
    dialog = WorkPlanBoardDialog(SlowService(), principal, project.id, language="Русский", background_workers=workers)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(entered.is_set, timeout=10000)
    assert len(workers) == 1
    dialog.close()
    assert dialog.isVisible()
    release.set()
    wait_board(qtbot, dialog.board)
    assert not workers
    dialog.close()
    assert not dialog.isVisible()


def test_statistics_page_keeps_qt_responsive_during_real_background_report_read(qtbot, tmp_path):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QTabWidget
    from kraken_hub.presentation.qt.parts.statistics_panel import _statistics_panel

    local, principal, project, layer, performer = setup_project(tmp_path)
    entered, release = Event(), Event()

    class SlowService:
        def __getattr__(self, name):
            return getattr(local, name)

        def activity_records(self, *, as_of=None):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Test release was not signalled")
            return local.activity_records(as_of=as_of)

    workers = set()
    panel = _statistics_panel(SlowService(), principal, background_workers=workers, async_reads=True)
    qtbot.addWidget(panel)
    panel.resize(1250, 900)
    panel.show()
    qtbot.waitUntil(entered.is_set, timeout=10000)
    ticks = []
    QTimer.singleShot(0, lambda: ticks.append(True))
    qtbot.waitUntil(lambda: bool(ticks), timeout=1000)
    assert panel._report_worker is not None and workers
    release.set()
    qtbot.waitUntil(lambda: panel._report_worker is None and not workers, timeout=15000)
    tabs = panel.findChild(QTabWidget, "statisticsTabs")
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Сводка", "Динамика"]
    assert panel.findChild(WorkPlanBoardWidget) is None
    panel.close()


@pytest.mark.parametrize("backend", ("local", "server", "older-server", "server-without-overdue-details"))
def test_statistics_metric_details_preserve_project_and_period(qtbot, tmp_path, backend):
    from dataclasses import replace
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from PyQt6.QtCore import QDateTime
    from PyQt6.QtWidgets import QComboBox, QDateTimeEdit, QDialog, QLabel, QTableWidget

    from kraken_hub.presentation.qt.parts.statistics_panel import _statistics_panel
    from kraken_manager.application.reporting import ActivityRecord, ReportFilters, ReportGranularity, ReportService

    local, principal, project, layer, performer = setup_project(tmp_path)
    seed_plan(local, principal, project, layer, performer)
    at = datetime.now(UTC)
    other = SimpleNamespace(id="other", name="Other project", state=SimpleNamespace(value="active"))
    review_records = (
        ActivityRecord(
            "accepted",
            at,
            "ReviewBatchAccepted",
            str(project.id),
            payload={"title": "Accepted work", "review_batch_id": "batch"},
        ),
        ActivityRecord(
            "accepted-again",
            at,
            "ReviewAccepted",
            str(project.id),
            payload={"title": "Accepted work", "review_batch_id": "batch"},
        ),
        ActivityRecord("changes", at, "ReviewChangesRequested", str(project.id), payload={"title": "Rework"}),
        ActivityRecord("late", at, "work.updated", str(project.id), status="overdue", payload={"title": "Late work"}),
        ActivityRecord("other", at, "ReviewBatchAccepted", other.id, payload={"title": "Other work"}),
        ActivityRecord(
            "old", at - timedelta(days=1), "ReviewBatchAccepted", str(project.id), payload={"title": "Old work"}
        ),
    )
    records = (*local.activity_records(), *review_records)
    requests = []

    class Service:
        def list_projects(self, *, include_archived):
            return (project, other)

        def activity_records(self, *, as_of=None):
            return tuple(record for record in records if as_of is None or record.recorded_at <= as_of)

        def is_remote_project(self, project_id):
            return backend != "local" and project_id == str(project.id)

        def statistics(self, project_id, *, start, end, timezone):
            filters = ReportFilters(start, end, project_ids=frozenset({project_id}))
            report = ReportService()
            metrics = report.aggregate(records, filters)
            if backend == "older-server":
                metrics = replace(
                    metrics,
                    values={key: value for key, value in metrics.values.items() if key != "reported_effort_hours"},
                )
            elif backend == "server-without-overdue-details":
                metrics = replace(metrics, event_ids_by_metric={
                    key: value for key, value in metrics.event_ids_by_metric.items() if key != "overdue"
                })
            return metrics, {
                unit.value: report.aggregate_series(records, filters, unit, timezone=timezone)
                for unit in ReportGranularity
            }

        def history(self, project_id, *, as_of):
            requests.append((project_id, as_of))
            assert project_id == str(project.id)
            return tuple(
                record for record in records if record.project_id == project_id and record.recorded_at <= as_of
            )

    panel = _statistics_panel(Service(), async_reads=True)
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitUntil(lambda: panel._report_worker is None)
    projects = panel.findChild(QComboBox, "statisticsProjectFilter")
    start = panel.findChild(QDateTimeEdit, "statisticsStart")
    end = panel.findChild(QDateTimeEdit, "statisticsEnd")
    projects.setCurrentIndex(projects.findData(str(project.id)))
    start.setDateTime(QDateTime.fromSecsSinceEpoch(int((at - timedelta(minutes=15)).timestamp())))
    end.setDateTime(QDateTime.fromSecsSinceEpoch(int((at + timedelta(minutes=15)).timestamp())))
    selected = (projects.currentData(), start.dateTime(), end.dateTime())
    refresh = next(button for button in panel.findChildren(QPushButton) if button.text() == "Обновить")
    qtbot.mouseClick(refresh, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: panel._report_worker is None)
    for key, expected_name, expected_value in (
        ("accepted", "Accepted work", "2"),
        ("overdue", "Late work", "1"),
        ("changes_requested", "Rework", "1"),
        ("reported_effort_hours", "Mask review", "3 ч"),
    ):
        button = panel.findChild(QPushButton, f"statisticsMetric_{key}")
        assert button.text().endswith(expected_value)
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: panel._report_worker is None)
        dialog = panel.findChild(QDialog, "statisticsMetricDetails")
        scope = dialog.findChild(QLabel, "statisticsMetricScope").text()
        assert project.name in scope
        assert all(value.toString("dd.MM.yyyy HH:mm") in scope for value in selected[1:])
        works = dialog.findChild(QTableWidget, "statisticsMetricWorks")
        assert works.rowCount() == 1
        assert works.item(0, 0).text() == expected_name
        assert works.item(0, 1).text() == project.name
        assert works.item(0, 3).text() == expected_value
        dialog.close()
        qtbot.waitUntil(lambda: panel.findChild(QDialog, "statisticsMetricDetails") is None)
        assert (projects.currentData(), start.dateTime(), end.dateTime()) == selected
    end.setDateTime(end.dateTime().addDays(1))
    assert not button.isEnabled()
    expected_end = datetime.fromtimestamp(selected[2].toSecsSinceEpoch(), UTC)
    expected_end = expected_end.replace(second=59, microsecond=999999)
    assert requests == [(str(project.id), expected_end)]

@pytest.mark.parametrize("via_board", [True, False], ids=["board", "plan"])
def test_issue_exact_task_and_reload_linked_card(qtbot, tmp_path, monkeypatch, via_board):
    from kraken_manager.domain.identity import Performer, Principal, ProjectRole
    from tests.test_work_orders import _project_with_frames, _service

    service = _service(tmp_path)
    owner, performer, project, layer, images, _ = _project_with_frames(service, tmp_path / "source")
    principal = Principal.local(subject="issuer", display_name="Task issuer")
    service.identities.save(principal)
    service.assign_project_role(
        principal=owner.principal, project=project, target_principal_id=principal.id, role=ProjectRole.VIEWER,
        expected_revision=0, idempotency_key="issuer-role",
    )
    issuer = service.performers.create(Performer.create(name="Supervisor", color="#224488", principal_id=principal.id))
    assignment = {"assignment": {"performer_id": performer.id}, "responsible": {"performer_id": issuer.id}} if via_board else {
        "assignment": {"performer_id": issuer.id},
    }
    receiver = service.create_manual_performer(name="Mask specialist", color="#778899")
    plan = service.create_work_plan(project_id=project.id, title="Masks", principal=owner.principal, idempotency_key="plan")
    for title, scope in (
        ("Whole project", {}),
        ("Frame 2", {"layer_ids": [layer.id], "frame_coordinates": [[2, 1]]}),
    ):
        plan = service.mutate_work_plan(
            project_id=project.id, plan_id=plan.id, principal=owner.principal, expected_revision=plan.revision,
            operation="add_item", idempotency_key=title,
            arguments={"item": {"title": title, "scope": scope, **assignment}},
        )
    target = plan.items[1]
    issued = []
    destination = tmp_path / "usb"
    destination.mkdir()

    def issue(reference):
        assert reference == WorkReference(project.id, plan.id, target.id)
        issued.append(service.issue_work(
            principal=principal, project_id=project.id, layer_id=layer.id, kind="vectorize",
            placement="external", assignee_id=receiver.id, coordinates=((2, 1),),
            image_representation_id=str(images.id), destination_parent=destination,
            idempotency_key="issue-selected", work_reference=reference,
        ))
        return True

    dialog = WorkPlanningDialog(service, principal, project.id, language="English", issue_planned_frames=issue)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert not dialog.issue_button.isEnabled()
    dialog._select_work_item(target.id)
    assert dialog.issue_button.isEnabled()
    if via_board:
        dialog.open_board()
        board = dialog._board_dialog.board
        wait_board(qtbot, board)
        card = board.columns["planned"].findItems("Frame 2", Qt.MatchFlag.MatchStartsWith)[0]
        board.show_task(card)
        assert "Responsible person: Supervisor" in board.details.toPlainText()
        assert board.issue_button.isEnabled()
        qtbot.mouseClick(board.issue_button, Qt.MouseButton.LeftButton)
        wait_board(qtbot, board)
        assert board.columns["issued"].count() == 1
        board.show_task(board.columns["issued"].item(0))
        assert not board.issue_button.isEnabled()
        assert "Frame issuance: Issued" in board.details.toPlainText()
        assert f"Issued by: {principal.display_name} · Recipient: {receiver.name}" in board.details.toPlainText()
        dialog._board_dialog.close()
    else:
        qtbot.mouseClick(dialog.issue_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert len(issued) == 1
    assert dialog.selected_item().id == target.id
    assert dialog.selected_item().work_order_ids == (issued[0].id,)
    assert dialog.selected_item().state == "planned"
    assert "Frames issued" in dialog.items.item(dialog.items.currentRow(), 1).text()
    assert not dialog.issue_button.isEnabled()
    assert f"Issued by: {principal.display_name} · Recipient: {receiver.name}" in dialog.issue_participants.text()

    reference = WorkReference(project.id, plan.id, target.id)
    pending = {reference}
    monkeypatch.setattr(service, "pending_frame_issue", pending.__contains__, raising=False)
    resumed = []

    def resume(selected):
        resumed.append(selected)
        pending.remove(selected)
        return True

    if via_board:
        dialog.open_board()
        view = dialog._board_dialog.board
        wait_board(qtbot, view)
        view._issue_planned_frames = resume
        linked_card = view.columns["issued"].item(0)
        view.live_snapshot.setChecked(False)
        view.show_task(linked_card)
        assert not view.issue_button.isEnabled()
        view.live_snapshot.setChecked(True)
        view.show_task(linked_card)
    else:
        view = dialog
        view._issue_planned_frames = resume
        dialog._select_work_item(plan.items[0].id)
        assert dialog.issue_button.text() == "Issue work…"
        dialog._select_work_item(target.id)
    assert view.issue_button.isEnabled()
    assert view.issue_button.text() == "Resume writing to drive…"
    qtbot.mouseClick(view.issue_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: view._worker is None and dialog._worker is None)
    assert resumed == [reference]
    assert service.get_work_plan(project.id, plan.id).item(target.id).work_order_ids == (issued[0].id,)
    if via_board:
        view.show_task(view.columns["issued"].item(0))
    assert view.issue_button.text() == "Issue work…"
    assert not view.issue_button.isEnabled()
