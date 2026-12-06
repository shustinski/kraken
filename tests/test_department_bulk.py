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
    panel.views.setCurrentIndex(1)
    panel.refresh()
    qtbot.waitUntil(lambda: panel.queue.rowCount() == 2 and panel._worker is None)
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
