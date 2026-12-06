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
