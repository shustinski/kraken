from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from kraken_manager.application.department_work import DepartmentWork
from kraken_manager.application.errors import AuthorizationError, NotFoundError
from kraken_manager.domain.identity import Performer, Principal
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.filesystem import FilesystemEventStore
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.persistent_services_parts.department import DepartmentMixin
from kraken_server.persistent_services_parts.create_project import CreateProjectMixin
from kraken_server.persistent_services_parts.work_planning import WorkPlanningMixin


def uid():
    return str(uuid4())


@pytest.fixture
def task_data(tmp_path):
    actors = {name: Principal.local(subject=name, display_name=name) for name in ("admin", "manager", "owner", "other")}
    owner = Performer.create(name="Owner", color="#123456", principal_id=actors["owner"].id)
    other = Performer.create(name="Other", color="#654321", principal_id=actors["other"].id)
    now = datetime.now(UTC)
    old = now - timedelta(days=120)
    events = FilesystemEventStore(tmp_path, DepartmentWork.scope_id)
    department = DepartmentWork(events)
    for person in (owner, other):
        department.set_member(person.id, True, actor=actors["admin"], at=old - timedelta(days=1))
    created = department.add_task(
        {
            "title": "Old completed task",
            "description": "Exact card description",
            "performer_id": owner.id,
            "completed_at": old.isoformat(),
            "hours": 2.5,
            "review_required": False,
            "note": "Old task note",
        },
        owner,
        actor=actors["admin"],
        at=old,
        key="old-task",
    )
    department.add_task(
        {"title": "Private sibling", "performer_id": other.id}, other, actor=actors["admin"], at=old, key="sibling"
    )
    return SimpleNamespace(
        department=department, events=events, actors=actors, owner=owner, other=other, now=now, old=old, created=created
    )


def test_department_reference_roundtrip_preserves_project_reference_parser():
    from kraken_manager.domain.work_reference import DepartmentTaskReference

    item_id = uid()
    ref = DepartmentTaskReference(item_id)
    assert str(ref) == f"kraken://department-task/{item_id}"
    assert DepartmentTaskReference.parse(str(ref)) == ref
    legacy = WorkReference(uid(), uid(), uid())
    assert WorkReference.parse(str(legacy)) == legacy
    with pytest.raises(ValueError):
        WorkReference.parse(str(ref))
    with pytest.raises(ValueError):
        DepartmentTaskReference.parse(str(legacy))


@pytest.mark.parametrize(
    "value",
    [
        "",
        "kraken://department-task/not-uuid",
        "https://department-task/{}",
        "kraken://department-task/{}/extra",
        "kraken://department-task/{}?x=1",
        "kraken://department-task/{}#fragment",
    ],
)
def test_department_reference_rejects_invalid_links(value):
    from kraken_manager.domain.work_reference import DepartmentTaskReference

    with pytest.raises(ValueError):
        DepartmentTaskReference.parse(value.format(uid()))


def test_exact_old_task_read_is_not_limited_by_current_period(task_data):
    data = task_data
    report = data.department.timeline((data.owner, data.other), (), start=data.now, end=data.now, now=data.now)
    assert all(task["item_id"] != data.created["item_id"] for task in report["tasks"])
    task = data.department.get_task(
        data.created["item_id"], actor=data.actors["owner"], manager=False, performer=data.owner, at=data.now
    )
    assert task["item_id"] == data.created["item_id"]
    assert task["project_id"] is None
    assert task["title"] == "Old completed task"
    assert task["reported_effort_hours"] == 2.5
    assert task["changes"]
    assert "Private sibling" not in str(task)


def test_exact_task_authorization_uses_current_assignment_membership_and_active_identity(task_data):
    data = task_data
    task_id = data.created["item_id"]
    manager_task = data.department.get_task(task_id, actor=data.actors["manager"], manager=True, at=data.now)
    assert manager_task["title"] == "Old completed task"
    for actor, performer in (
        (data.actors["other"], data.other),
        (data.actors["owner"], None),
        (data.actors["owner"], replace(data.owner, active=False)),
        (data.actors["owner"], replace(data.owner, principal_id=data.actors["other"].id)),
    ):
        with pytest.raises(AuthorizationError):
            data.department.get_task(task_id, actor=actor, manager=False, performer=performer, at=data.now)
    data.department.set_member(data.owner.id, False, actor=data.actors["admin"], at=data.now)
    with pytest.raises(AuthorizationError):
        data.department.get_task(task_id, actor=data.actors["owner"], manager=False, performer=data.owner, at=data.now)
    assert (
        data.department.get_task(task_id, actor=data.actors["manager"], manager=True, at=data.now)["item_id"] == task_id
    )
    with pytest.raises(NotFoundError):
        data.department.get_task(uid(), actor=data.actors["manager"], manager=True, at=data.now)


class Backend(DepartmentMixin, WorkPlanningMixin, CreateProjectMixin):
    def __init__(self, data):
        self.data = data
        self.performer_store = SimpleNamespace(get_by_principal=self._performer)

    def _performer(self, principal_id):
        return next(
            (person for person in (self.data.owner, self.data.other) if person.principal_id == principal_id), None
        )

    def _actor(self, principal_id):
        return next(actor for actor in self.data.actors.values() if actor.id == principal_id)

    def principal_system_roles(self, principal_id):
        if principal_id == self.data.actors["admin"].id:
            return ("server_admin",)
        if principal_id == self.data.actors["manager"].id:
            return ("department_manager",)
        return ()

    @contextmanager
    def uow_factory(self):
        yield SimpleNamespace(event_store=self.data.events)


def client_for(data):
    return TestClient(
        create_app(
            services=Backend(data),
            session_resolver=lambda token: SessionPrincipal(
                str(data.actors[token].id),
                "local",
                token,
            ),
        )
    )


def test_exact_task_http_route_authorizes_manager_and_assignee_only(task_data):
    data = task_data
    client = client_for(data)
    route = f"/api/v1/department/tasks/{data.created['item_id']}"
    for subject in ("admin", "manager", "owner"):
        response = client.get(route, headers={"Authorization": f"Bearer {subject}"})
        assert response.status_code == 200, response.text
        assert response.json()["item_id"] == data.created["item_id"]
        assert "Private sibling" not in response.text
    response = client.get(route, headers={"Authorization": "Bearer other"})
    assert response.status_code == 403
    assert "Old completed task" not in response.text
    assert client.get(route).status_code == 401
    assert (
        client.get("/api/v1/department/tasks/not-a-uuid", headers={"Authorization": "Bearer manager"}).status_code
        == 422
    )
    assert (
        client.get(f"/api/v1/department/tasks/{uid()}", headers={"Authorization": "Bearer manager"}).status_code == 404
    )


def test_task_link_remains_valid_after_archive(task_data):
    data = task_data
    current = data.department.get_task(data.created["item_id"], actor=data.actors["manager"], manager=True, at=data.now)
    data.department.command(
        {**data.created, "revision": current["plan_revision"], "operation": "archive"},
        actor=data.actors["manager"],
        manager=True,
        at=data.now,
        key="archive",
    )
    task = data.department.get_task(
        data.created["item_id"], actor=data.actors["owner"], manager=False, performer=data.owner, at=data.now
    )
    assert task["archived"]
    assert task["title"] == "Old completed task"


def test_reassignment_revokes_previous_assignee_deep_link_access(task_data):
    data = task_data
    created = data.department.add_task(
        {"title": "Reassigned", "performer_id": data.owner.id},
        data.owner,
        actor=data.actors["manager"],
        at=data.now,
        key="to-reassign",
    )
    client = client_for(data)
    route = f"/api/v1/department/tasks/{created['item_id']}"
    owner_headers = {"Authorization": "Bearer owner"}
    other_headers = {"Authorization": "Bearer other"}
    assert client.get(route, headers=owner_headers).status_code == 200
    assert client.get(route, headers=other_headers).status_code == 403
    data.department.command(
        {**created, "operation": "schedule", "performer_id": data.other.id},
        actor=data.actors["manager"],
        manager=True,
        performer=data.other,
        at=data.now,
        key="reassign",
    )
    assert client.get(route, headers=owner_headers).status_code == 403
    assert client.get(route, headers=other_headers).status_code == 200


def test_manual_department_row_copies_permanent_link(qtbot, task_data):
    from PyQt6.QtWidgets import QApplication
    from kraken_hub.presentation.qt.department_panel import DepartmentPanel
    from kraken_manager.domain.work_reference import DepartmentTaskReference

    data = task_data
    report = data.department.timeline((data.owner,), (), start=data.old, end=data.old, now=data.now)
    panel = DepartmentPanel(SimpleNamespace(), set(), personal=True)
    qtbot.addWidget(panel)
    panel._display_personal(report["tasks"])
    panel.show()
    panel.tasks.setCurrentRow(0)
    assert panel.copy_project_link.isVisible()
    panel.copy_project_link.click()
    assert DepartmentTaskReference.parse(QApplication.clipboard().text()).item_id == data.created["item_id"]


def test_global_open_department_link_loads_exact_old_card_and_keeps_project(qtbot, monkeypatch, task_data):
    from PyQt6.QtWidgets import QInputDialog, QWidget
    from kraken_hub.infrastructure.remote.parts.work_planning import WorkPlanningMixin as RemotePlanningMixin
    from kraken_hub.presentation.qt.parts.construction import ConstructionMixin
    from kraken_manager.domain.work_reference import DepartmentTaskReference

    data = task_data
    client = client_for(data)
    requests = []

    class Remote(RemotePlanningMixin):
        def _call(self, method, path):
            requests.append((method, path))
            response = client.request(method, path, headers={"Authorization": "Bearer owner"})
            response.raise_for_status()
            return response.json()

    class Controller(ConstructionMixin):
        def __init__(self):
            self.shell = QWidget()
            self.service = SimpleNamespace(remote=Remote())
            self._background_workers = set()
            self._project_id = "current-project-must-stay"
            self.errors = []
            self._error = self.errors.append

    controller = Controller()
    qtbot.addWidget(controller.shell)
    ref = DepartmentTaskReference(data.created["item_id"])
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: (str(ref), True))
    controller.open_work_reference()
    assert not controller.errors
    dialog = controller._department_task_dialog
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert requests == [("GET", f"/api/v1/department/tasks/{ref.item_id}")]
    text = dialog.details.toPlainText()
    assert "Old completed task" in text
    assert "Exact card description" in text
    assert "Old task note" in text
    assert "Private sibling" not in text
    assert controller._project_id == "current-project-must-stay"
    assert not controller._background_workers
    assert dialog.details.isReadOnly()


def test_global_open_legacy_project_link_keeps_existing_dispatch(qtbot, monkeypatch):
    from PyQt6.QtWidgets import QInputDialog, QWidget
    from kraken_hub.presentation.qt.parts.construction import ConstructionMixin

    opened = []
    controller = SimpleNamespace(
        shell=QWidget(),
        _error=lambda text: pytest.fail(text),
        open_work_planning=lambda *, reference: opened.append(reference),
    )
    qtbot.addWidget(controller.shell)
    reference = WorkReference(uid(), uid(), uid())
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: (str(reference), True))
    ConstructionMixin.open_work_reference(controller)
    assert opened == [reference]


def test_linked_card_clears_contents_when_access_is_revoked(qtbot, task_data):
    from kraken_hub.presentation.qt.department_panel import DepartmentTaskDialog
    from kraken_manager.domain.work_reference import DepartmentTaskReference

    data = task_data

    class Remote:
        def department_get_task(self, item_id):
            return data.department.get_task(
                item_id, actor=data.actors["owner"], manager=False, performer=data.owner, at=data.now
            )

    dialog = DepartmentTaskDialog(Remote(), DepartmentTaskReference(data.created["item_id"]))
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert "Old completed task" in dialog.details.toPlainText()
    data.department.set_member(data.owner.id, False, actor=data.actors["admin"], at=data.now)
    dialog.refresh_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert dialog.details.toPlainText() == ""
    assert "Не удалось" in dialog.status.text()


def test_linked_card_keeps_worker_alive_until_read_finishes(qtbot, task_data):
    from threading import Event
    from kraken_hub.presentation.qt.department_panel import DepartmentTaskDialog
    from kraken_manager.domain.work_reference import DepartmentTaskReference

    data = task_data
    gate = Event()

    class Remote:
        def department_get_task(self, item_id):
            assert gate.wait(5)
            return data.department.get_task(item_id, actor=data.actors["manager"], manager=True, at=data.now)

    workers = set()
    dialog = DepartmentTaskDialog(
        Remote(), DepartmentTaskReference(data.created["item_id"]), background_workers=workers
    )
    qtbot.addWidget(dialog)
    dialog.show()
    try:
        dialog.close()
        dialog.reject()
        assert dialog.isVisible()
        assert workers
        assert not dialog.refresh_button.isEnabled()
    finally:
        gate.set()
        qtbot.waitUntil(lambda: dialog._worker is None)
    assert not workers
    assert dialog.close()
