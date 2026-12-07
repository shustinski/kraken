from datetime import UTC, datetime, timedelta

import pytest

from kraken_manager.application.department_work import DepartmentWork
from kraken_manager.application.errors import ConflictError
from kraken_manager.domain.identity import Principal
from kraken_manager.infrastructure.filesystem import FilesystemEventStore


def test_overdue_escalation_preview_is_read_only_and_apply_is_idempotent(tmp_path):
    actor = Principal.local(subject="manager", display_name="Руководитель")
    store = FilesystemEventStore(tmp_path, DepartmentWork.scope_id)
    department = DepartmentWork(store)
    now = datetime(2026, 12, 6, 10, tzinfo=UTC)
    late = department.add_task(
        {"title": "Просрочено", "planned_finish": (now - timedelta(days=1)).isoformat()},
        None, actor=actor, at=now, key="late",
    )
    department.add_task(
        {"title": "Без срока"}, None, actor=actor, at=now, key="open",
    )
    position = store.last_global_position()
    preview = department.preview_overdue(at=now)
    assert store.last_global_position() == position
    assert [row["status"] for row in preview["tasks"]] == ["overdue", "no_due"]
    assert preview["tasks"][0]["item_id"] == late["item_id"]
    with pytest.raises(ConflictError):
        department.escalate_overdue(actor=actor, at=now, revision=preview["revision"] - 1, key="stale")
    action = dict(actor=actor, at=now, revision=preview["revision"], key="confirmed")
    applied = department.escalate_overdue(**action)
    assert applied["changed"] == [late["item_id"]]
    assert department.escalate_overdue(**action) == applied
    assert store.last_global_position() == position + 1
    assert department.preview_overdue(at=now)["tasks"][0]["status"] == "already_urgent"
    queue = department.timeline((), (), start=now, end=now, now=now)["queue"]
    task = next(row for row in queue if row["item_id"] == late["item_id"])
    assert task["priority"] == 2
    assert task["automation"][-1]["actor"] == actor.display_name


def test_scheduled_escalation_is_opt_in_and_audits_the_system_actor(tmp_path):
    actor = Principal.local(subject="manager", display_name="Руководитель")
    store = FilesystemEventStore(tmp_path, DepartmentWork.scope_id)
    department = DepartmentWork(store)
    now = datetime(2026, 12, 6, 10, tzinfo=UTC)
    late = department.add_task(
        {"title": "Ожидает передачи", "planned_finish": now.isoformat()},
        None, actor=actor, at=now, key="late",
    )
    check = now + timedelta(minutes=1)
    assert department.run_overdue_cycle(at=check) == []
    department.set_overdue_automatic(True, actor=actor, at=check)
    assert department.run_overdue_cycle(at=check) == [late["item_id"]]
    position = store.last_global_position()
    assert department.run_overdue_cycle(at=check + timedelta(minutes=1)) == []
    assert store.last_global_position() == position
    task, = department.timeline((), (), start=now, end=check, now=check)["queue"]
    assert task["automation"][0]["actor"] == "Автоматизация отдела"
    department.set_overdue_automatic(False, actor=actor, at=check)
    assert not department.preview_overdue(at=check)["automatic"]


def test_response_deadline_escalates_unassigned_work_before_delivery_is_due(tmp_path):
    actor = Principal.local(subject="manager", display_name="Руководитель")
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    now = datetime(2026, 12, 6, 10, tzinfo=UTC)
    delivery = now + timedelta(days=1)
    department.add_task({
        "title": "Подготовить стенд", "response_due_at": now.isoformat(),
        "planned_finish": delivery.isoformat(),
    }, None, actor=actor, at=now, key="response-task")
    check = now + timedelta(minutes=1)
    task, = department.timeline((), (), start=now, end=check, now=check)["queue"]
    assert task["response_overdue"]
    assert not task["overdue"]
    assert task["response_due_at"] == now.isoformat()
    preview = department.preview_overdue(at=check)
    assert preview["tasks"][0]["status"] == "overdue"
    assert preview["tasks"][0]["reason"] == "assignment"
