from datetime import UTC, datetime
from uuid import uuid4

import pytest

from kraken_manager.application.department_work import DepartmentWork
from kraken_manager.application.errors import ConflictError
from kraken_manager.domain.identity import Performer, Principal
from kraken_manager.infrastructure.filesystem import FilesystemEventStore


def test_bulk_assignment_is_atomic_and_replays_only_the_exact_request(tmp_path):
    manager = Principal.local(subject="manager", display_name="Руководитель")
    worker = Principal.local(subject="worker", display_name="Сотрудник")
    performer = Performer.create(name=worker.display_name, color="#123456", principal_id=worker.id)
    store = FilesystemEventStore(tmp_path, DepartmentWork.scope_id)
    department = DepartmentWork(store)
    now = datetime(2026, 12, 6, 10, tzinfo=UTC)
    department.set_member(performer.id, True, actor=manager, at=now)
    created = [
        department.add_task({"title": title}, None, actor=manager, at=now, key=title)
        for title in ("First", "Second")
    ]
    ids = [task["item_id"] for task in created]
    revision = created[-1]["revision"]
    position = store.last_global_position()
    args = dict(performer=performer, actor=manager, at=now, revision=revision, key="batch")
    with pytest.raises(ValueError):
        department.bulk_assign([ids[0], str(uuid4())], **args)
    assert store.last_global_position() == position
    result = department.bulk_assign(ids, **args)
    assert result["changed"] == ids
    assert department.bulk_assign(ids, **args) == result
    with pytest.raises(ConflictError):
        department.bulk_assign(ids[:1], **args)
    assert store.last_global_position() == position + 1
    report = department.timeline((performer,), (), start=now, end=now, now=now)
    assert not report["queue"]
    assert {task["item_id"] for task in report["tasks"]} == set(ids)


def test_manager_bulk_assigns_selected_rows_from_queue(qtbot, tmp_path):
    from PyQt6.QtCore import QItemSelection, QItemSelectionModel, QTimer
    from PyQt6.QtWidgets import QApplication, QDialogButtonBox

    from kraken_hub.presentation.qt.department_panel import DepartmentPanel

    manager = Principal.local(subject="manager", display_name="Руководитель")
    performer = Performer.create(name="Исполнитель", color="#123456")
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    now = datetime.now(UTC)
    department.set_member(performer.id, True, actor=manager, at=now)
    for title in ("First", "Second"):
        department.add_task({"title": title}, None, actor=manager, at=now, key=title)

    class Remote:
        def department_timeline(self, start, end):
            return department.timeline((performer,), (), start=start, end=end, now=datetime.now(UTC)) | {"projects": []}

        def department_bulk_assign(self, payload, *, idempotency_key):
            return department.bulk_assign(
                payload["item_ids"], performer=performer, revision=payload["revision"],
                actor=manager, at=datetime.now(UTC), key=idempotency_key,
            )

    panel = DepartmentPanel(Remote(), set())
    qtbot.addWidget(panel)
    panel.show()
    panel.refresh()
    qtbot.waitUntil(lambda: panel.queue.rowCount() == 2 and panel._worker is None)
    assert panel.views.currentWidget() is panel.overview
    assert panel.attention_table.rowCount() == 2
    assert panel.attention_buttons["queue"].text().endswith("2")
    panel.attention_buttons["queue"].click()
    assert panel.views.currentWidget() is panel.queue_page
    model = panel.queue.model()
    selection = QItemSelection(model.index(0, 0), model.index(1, 0))
    panel.queue.selectionModel().select(
        selection, QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
    )
    assert panel.bulk_assignment_button.isEnabled()

    def accept():
        dialog = QApplication.activeModalWidget()
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    QTimer.singleShot(0, accept)
    panel.bulk_assignment_button.click()
    qtbot.waitUntil(lambda: panel._worker is None and panel.queue.rowCount() == 0)
    assert all(row["current_performer_id"] == performer.id for row in panel.report["tasks"])


def test_overview_drills_into_assignee_day_and_task(qtbot, tmp_path):
    from PyQt6.QtCore import QDate, Qt

    from kraken_hub.presentation.qt.department_panel import DepartmentPanel

    manager = Principal.local(subject="manager", display_name="Руководитель")
    employee = Performer.create(name="Ирина", color="#123456", principal_id=manager.id)
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    now = datetime(2026, 12, 2, 12, tzinfo=UTC)
    department.set_member(employee.id, True, actor=manager, at=now)
    task = department.add_task(
        {"title": "Проверить контроллер", "performer_id": employee.id,
         "planned_start": now.isoformat(), "planned_finish": now.isoformat()},
        employee, actor=manager, at=now, key="controller",
    )
    for operation in ("start", "block"):
        task = department.command(
            {**task, "operation": operation, "comment": "Ожидаем плату"},
            actor=manager, manager=True, at=now, key=operation,
        )
    department.add_task({"title": "Акт"}, None, actor=manager, at=now, key="unassigned")
    panel = DepartmentPanel(object(), set())
    qtbot.addWidget(panel)
    day = QDate(2026, 12, 2)
    panel._display(department.timeline((employee,), (), start=now, end=now, now=now), day, day)
    panel.show()
    assert panel.attention_table.rowCount() == 2
    assert panel.attention_table.item(0, 1).text() == "Проверить контроллер"
    assert panel.attention_buttons["blocked"].text().endswith("1")
    cell = panel.attention_table.visualItemRect(panel.attention_table.item(0, 1))
    qtbot.mouseClick(panel.attention_table.viewport(), Qt.MouseButton.LeftButton, pos=cell.center())
    assert panel.views.currentWidget() is panel.timeline_page
    assert panel._key == (employee.id, day)
    assert panel.timeline.currentColumn() == 1
    text = panel.timeline.currentItem().text()
    assert "План\nПроверить контроллер" in text and "Факт\n" in text
    assert "Ожидаем плату" in panel.details.toPlainText()
