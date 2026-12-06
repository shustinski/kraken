from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from kraken_manager.application.department_work import DepartmentWork
from kraken_manager.domain.common import PrincipalId
from kraken_manager.domain.identity import Performer, Principal, PrincipalProvider
from kraken_manager.infrastructure.filesystem import FilesystemEventStore

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_department_dispatch_from_queue_to_employee_to_acceptance(tmp_path):
    from kraken_manager.application.errors import AuthorizationError

    admin = Principal.local(subject="admin", display_name="Руководитель")
    irina = Principal.local(subject="irina", display_name="Ирина")
    outsider = Principal.local(subject="other", display_name="Другой сотрудник")
    person = Performer.create(name="Ирина", color="#123456", principal_id=irina.id)
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    now = datetime(2026, 12, 6, 10, tzinfo=UTC)
    department.set_member(person.id, True, actor=admin, at=now)
    created = department.add_task(
        {"title": "Подготовить стенд", "priority": 2, "kind": "research", "description": "Нужны измерения"},
        None, actor=admin, at=now, key="new",
    )
    queued = department.timeline((person,), (), start=now, end=now, now=now)["queue"][0]
    assert (queued["item_id"], queued["priority"]) == (created["item_id"], 2)
    assert (queued["kind"], queued["description"]) == ("research", "Нужны измерения")
    task = created

    def command(operation, actor, lead=False, **fields):
        performer = fields.pop("performer", None)
        return department.command(
            {**task, "operation": operation, **fields},
            actor=actor,
            manager=lead,
            at=now,
            key=str(uuid4()),
            performer=performer,
        )

    task = command(
        "schedule",
        admin,
        True,
        performer_id=person.id,
        planned_start=now.isoformat(),
        planned_finish=(now + timedelta(days=2)).isoformat(),
        estimated_hours=4,
        priority=1,
        performer=person,
    )
    with pytest.raises(AuthorizationError):
        command("start", outsider)
    with pytest.raises(AuthorizationError):
        command("comment", outsider, comment="Посторонний")
    request = {**task, "operation": "comment", "comment": "Схема на стенде"}
    noted = department.command(request, actor=irina, manager=False, at=now, key="comment")
    assert department.command(request, actor=irina, manager=False, at=now, key="comment") == noted
    task = noted
    task = command("start", irina)
    with pytest.raises(ValueError, match="больше нуля"):
        command("log_time", irina, hours=0)
    task = command("log_time", irina, hours=1.25, comment="Подготовка стенда")
    task = command("block", irina, comment="Нет комплектации")
    task = command("start", irina)
    task = command("submit", irina, hours=3)
    with pytest.raises(AuthorizationError):
        command("accept", irina)
    task = command("return", admin, True, comment="Добавить схему")
    task = command("submit", irina, hours=3.5)
    task = command("accept", admin, True)
    report = department.timeline((person,), (), start=now, end=now, now=now)
    assert not report["queue"]
    completed = report["tasks"][0]
    assert completed["state"] == "accepted"
    assert completed["reported_hours"] == 3.5
    assert completed["priority"] == 1
    assert [evt["hours"] for evt in completed["events"] if evt["action"] == "log_time"] == [1.25]
    assert any(evt.get("comment") == "Добавить схему" for evt in completed["events"])
    assert completed["comments"] == [{
        "at": now.isoformat(), "actor": irina.display_name, "text": "Схема на стенде",
    }]
    with pytest.raises(AuthorizationError):
        command("reopen", irina, comment="Новая проверка")
    with pytest.raises(ValueError, match="причину"):
        command("reopen", admin, True)
    task = command("reopen", admin, True, comment="Заменили модуль")
    reopened = department.timeline((person,), (), start=now, end=now, now=now)["tasks"][0]
    assert reopened["state"] == "running"
    assert reopened["actual_hours"] == 3.5
    assert reopened["events"][-1]["comment"] == "Заменили модуль"


def test_weekly_department_load_keeps_forecast_actual_and_unknown_separate():
    from datetime import date

    from kraken_manager.application.department_workload import load_by_employee

    base = dict(
        performer_id="irina",
        current_performer_id="irina",
        plan_id="a",
        state="running",
        is_leaf=True,
        reported_hours=0,
        planned_start=None,
        planned_finish=None,
        estimated_hours=0,
        remaining_hours=None,
    )
    report = load_by_employee(
        (
            {
                **base,
                "item_id": "a",
                "estimated_hours": 20,
                "remaining_hours": 15,
                "reported_hours": 5,
                "planned_start": "2026-12-01T09:00:00+00:00",
                "planned_finish": "2026-12-08T18:00:00+00:00",
            },
            {**base, "item_id": "b"},
            {**base, "item_id": "c", "state": "in_review", "reported_hours": 2},
        ),
        (
            {"id": "irina", "name": "Ирина", "capacity_hours": 6},
            {"id": "other", "name": "Юлия", "capacity_hours": None},
        ),
        date(2026, 12, 7),
        date(2026, 12, 13),
        timezone=UTC,
    )
    assert report[0] == {
        "name": "Ирина",
        "available": 30,
        "actual": 7,
        "planned": 5,
        "without_dates": 1,
        "without_estimate": 1,
    }
    assert report[1]["available"] is None


def test_department_roster_and_manual_task_keep_actual_and_recorded_dates(tmp_path):
    actor = Principal(PrincipalId(str(uuid4())), PrincipalProvider.LOCAL, "admin", "Администратор")
    first, second = (Performer.create(name=name, color="#123456") for name in ("Ирина", "Юлия"))
    now = datetime(2026, 12, 6, 10, tzinfo=UTC)
    actual = now - timedelta(days=1)
    store = FilesystemEventStore(tmp_path, DepartmentWork.scope_id)
    department = DepartmentWork(store)
    department.set_member(first.id, True, actor=actor, at=now - timedelta(days=2))
    department.set_member(second.id, True, actor=actor, at=now - timedelta(days=2))
    request = {
        "title": "Проверить стенд",
        "performer_id": first.id,
        "completed_at": actual.isoformat(),
        "hours": 2.5,
        "note": "Проверены кабели",
    }
    key = str(uuid4())
    created = department.add_task(request, first, actor=actor, at=now, key=key)
    assert department.add_task(request, first, actor=actor, at=now, key=key) == created
    with pytest.raises(ValueError, match="Дата выполнения ещё не наступила"):
        department.add_task(
            {**request, "completed_at": (now + timedelta(days=1)).isoformat()},
            first,
            actor=actor,
            at=now,
            key=str(uuid4()),
        )
    report = department.timeline((first, second), (), start=actual, end=now, now=now)
    assert [p["name"] for p in report["employees"]] == ["Ирина", "Юлия"]
    assert [p["name"] for p in report["members"]] == ["Ирина", "Юлия"]
    assert len(report["tasks"]) == 1
    task = report["tasks"][0]
    assert task["title"] == request["title"] and task["project_id"] is None
    assert task["reported_hours"] == 2.5
    completion = next(event for event in task["events"] if event["action"] == "manual_completed")
    assert completion["at"] == actual.isoformat()
    assert completion["recorded_at"] == now.isoformat()
    assert completion["actor"] == "Администратор"
    department.set_member(first.id, False, actor=actor, at=now + timedelta(minutes=1))
    later = now + timedelta(days=1)
    report = department.timeline((first, second), (), start=later, end=later, now=later)
    assert [p["name"] for p in report["employees"]] == ["Юлия"]
    report = department.timeline((first, second), (), start=actual, end=now, now=later)
    assert len(report["tasks"]) == 1


def test_department_routes_require_server_admin_and_project_access(tmp_path):
    from fastapi.testclient import TestClient

    from kraken_server.app import SessionPrincipal, create_app

    admin = Principal(PrincipalId(str(uuid4())), PrincipalProvider.LOCAL, "admin", "Администратор")
    ordinary = str(uuid4())
    employee = Performer.create(name="Ирина", color="#123456")
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    at = datetime.now(UTC)

    class Backend:
        def principal_system_roles(self, actor_id):
            return ("server_admin",) if actor_id == admin.id else ()

        def department_timeline(self, actor_id, start, end):
            return department.timeline((employee,), (), start=start, end=end, now=at)

        def department_set_member(self, actor_id, performer_id, included):
            assert actor_id == admin.id
            department.set_member(performer_id, included, actor=admin, at=at)

        def department_add_task(self, payload, context):
            assert str(context.actor_id) == admin.id
            return department.add_task(payload, employee, actor=admin, at=at, key=context.idempotency_key)

        def principal_has_project_access(self, project_id, actor_id):
            return False

    client = TestClient(
        create_app(
            services=Backend(),
            session_resolver=lambda token: SessionPrincipal(admin.id if token == "admin" else ordinary, "local", token),
        )
    )
    start = at - timedelta(days=1)
    period = {"start": start.isoformat(), "end": (at + timedelta(days=1)).isoformat()}
    headers = {"Authorization": "Bearer admin", "Idempotency-Key": str(uuid4())}
    viewer = {"Authorization": "Bearer viewer", "Idempotency-Key": str(uuid4())}
    path = "/api/v1/department"
    assert client.get(f"{path}/timeline", params=period, headers=viewer).status_code == 403
    assert client.put(f"{path}/members/{employee.id}", json={"included": True}, headers=viewer).status_code == 403
    task = {"title": "Подготовить стенд", "performer_id": employee.id, "completed_at": start.isoformat()}
    assert client.post(f"{path}/tasks", json=task, headers=viewer).status_code == 403
    assert client.put(f"{path}/members/{employee.id}", json={"included": True}, headers=headers).status_code == 204
    assert client.post(f"{path}/tasks", json={**task, "project_id": str(uuid4())}, headers=headers).status_code == 403
    created = client.post(f"{path}/tasks", json=task, headers=headers)
    assert created.status_code == 201, created.text
    result = client.get(f"{path}/timeline", params=period, headers=headers)
    assert result.status_code == 200, result.text
    assert result.json()["tasks"][0]["title"] == task["title"]


def test_department_timeline_and_manual_task_from_works_page(qtbot, qapp, tmp_path):
    from types import SimpleNamespace

    from PyQt6.QtCore import QDate, QTimer, Qt
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLineEdit

    from kraken_hub.presentation.qt.department_panel import DepartmentPanel
    from kraken_hub.presentation.qt.work_plan_board import install_works_page, refresh_works_department
    from kraken_manager.domain.identity import SystemRole
    from kraken_manager.presentation.qt.shell import ProjectManagerShell
    from kraken_core.theme import THEME_DARK, shared_theme_stylesheet

    actor = Principal(
        PrincipalId(str(uuid4())),
        PrincipalProvider.LOCAL,
        "admin",
        "Администратор",
        system_roles=frozenset({SystemRole.SERVER_ADMIN}),
    )
    performer = Performer.create(name="Ирина", color="#123456")
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))

    class Remote:
        auth = SimpleNamespace(principal=actor)

        def department_timeline(self, start, end):
            result = department.timeline((performer,), (), start=start, end=end, now=datetime.now(UTC))
            return {**result, "projects": []}

        def department_set_member(self, performer_id, included):
            department.set_member(performer_id, included, actor=actor, at=datetime.now(UTC))

        def department_add_task(self, payload, *, idempotency_key):
            return department.add_task(payload, performer, actor=actor, at=datetime.now(UTC), key=idempotency_key)

    shell = ProjectManagerShell()
    shell.setStyleSheet(shared_theme_stylesheet(THEME_DARK))
    qtbot.addWidget(shell)
    workers = set()
    service = SimpleNamespace(remote=Remote(), work_plan_analytics=object(), list_projects=lambda **_: ())
    install_works_page(shell, service, actor, workers)
    shell.show()
    qtbot.mouseClick(shell.rail_actions["works"], Qt.MouseButton.LeftButton)
    panel = shell.findChild(DepartmentPanel)
    qtbot.waitUntil(lambda: panel.report is not None and not workers)
    assert panel.timeline.rowCount() == 0

    def save_dialog(title=None, previous_day=False):
        dialog = next(child for child in panel.findChildren(QDialog) if child.isVisible())
        if title:
            dialog.findChild(QLineEdit, "departmentTaskTitle").setText(title)
        if previous_day:
            checked, date = dialog.times["completed_at"]
            checked.setChecked(True)
            date.setDate(QDate.currentDate().addDays(-1))
            dialog.hours.setValue(1.25)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    QTimer.singleShot(0, save_dialog)
    qtbot.mouseClick(panel.roster_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: panel.timeline.rowCount() == 1 and not workers)
    assert panel.timeline.item(0, 0).text() == performer.name
    assert panel.tasks.count() == 0
    period = (panel.start.date(), panel.end.date())
    QTimer.singleShot(0, lambda: save_dialog("Проверить документацию"))
    qtbot.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: panel.tasks.count() == 1 and not workers)
    panel.tasks.setCurrentRow(0)
    assert "Проверить документацию" in panel.details.toPlainText()
    assert "Администратор" in panel.details.toPlainText()
    assert (panel.start.date(), panel.end.date()) == period
    yesterday = QDate.currentDate().addDays(-1)
    if yesterday < panel.start.date():
        panel.start.setDate(yesterday)
        panel.refresh()
        qtbot.waitUntil(lambda: not workers)
    QTimer.singleShot(0, lambda: save_dialog("Проверить кабели", previous_day=True))
    qtbot.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: panel.tasks.count() == 2 and not workers)
    column = panel.start.date().daysTo(yesterday) + 1
    assert "Проверить кабели" in panel.timeline.item(0, column).text()
    panel.timeline.setCurrentCell(0, column)
    assert panel.tasks.count() == 1
    panel.tasks.setCurrentRow(0)
    details = panel.details.toPlainText()
    assert yesterday.toString("dd.MM.yyyy") in details and "Учтено за период: 1,25 ч" in details
    assert f"Записал: Администратор · {QDate.currentDate().toString('dd.MM.yyyy')}" in details
    qapp.processEvents()
    assert shell.grab().save(str(tmp_path / "department-timeline.png"))
    service.remote.auth.principal = Principal(
        PrincipalId(str(uuid4())), PrincipalProvider.LOCAL, "manager", "Руководитель",
        system_roles=frozenset({SystemRole.DEPARTMENT_MANAGER}),
    )
    refresh_works_department(shell, service, workers)
    managed = next(child for child in shell.findChildren(DepartmentPanel) if child is not panel)
    qtbot.waitUntil(lambda: not workers and managed.report is not None)
    assert managed.add_button.isEnabled()
    assert not managed.roster_button.isVisible()
    service.remote = SimpleNamespace(
        auth=SimpleNamespace(principal=Principal.local(subject="viewer", display_name="Оператор"))
    )
    refresh_works_department(shell, service, workers)
    assert not managed.isVisible()
    qtbot.waitUntil(lambda: shell.findChild(DepartmentPanel) is None and not workers)


def test_postgres_department_merges_authorized_project_and_non_project_tasks(database):
    from fastapi.testclient import TestClient

    from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
    from kraken_manager.domain.selection import FrameSelectionV1
    from kraken_manager.domain.workflows import PluginJob, PluginJobState
    from kraken_server.app import SessionPrincipal, create_app
    from kraken_server.services import CommandContext
    from tests.test_admin_project_workflows import project

    services, accounts, admin, _ = database
    other = accounts.create_account("other", "Second Administrator", "password")
    accounts.grant_global_role(other.account_id, "server_admin")
    second = Principal.local(subject="other", display_name="Second Administrator", principal_id=other.account_id)
    services.identities.save(second)
    employee = Performer.create(name="Ирина", color="#123456")
    services.performer_store = PostgresPerformerStore(services.engine)
    services.performer_store.create(employee)

    project_id = project(services, admin, "Контрольная плата")["project_id"]
    plan = services.transport_create_work_plan(
        project_id, {"title": "Проверка"}, CommandContext(admin.id, "department-project-plan", None)
    )
    now = datetime.now(UTC)
    previous_day = now - timedelta(days=1)
    client = TestClient(
        create_app(
            services=services,
            account_store=accounts,
            session_resolver=lambda token: SessionPrincipal(
                str(admin.id if token == "admin" else second.id), "local", token
            ),
        )
    )
    path = "/api/v1/department"
    headers = {"Authorization": "Bearer admin"}
    assert client.put(f"{path}/members/{employee.id}", json={"included": True}, headers=headers).status_code == 204
    for title, options in (
        ("Проверить документацию", {"completed_at": previous_day.isoformat(), "hours": 1.25}),
        ("Подготовить плату", {"project_id": project_id, "plan_id": plan["id"]}),
    ):
        response = client.post(
            f"{path}/tasks",
            json={"title": title, "performer_id": employee.id, **options},
            headers={**headers, "Idempotency-Key": str(uuid4())},
        )
        assert response.status_code == 201, response.text

    period = {"start": (now - timedelta(days=2)).isoformat(), "end": (now + timedelta(days=2)).isoformat()}
    response = client.get(f"{path}/timeline", params=period, headers=headers)
    assert response.status_code == 200, response.text
    report = response.json()
    tasks = {task["title"]: task for task in report["tasks"]}
    assert set(tasks) == {"Проверить документацию", "Подготовить плату"}
    assert tasks["Проверить документацию"]["reported_hours"] == 1.25
    assert tasks["Подготовить плату"]["project_id"] == project_id
    assert services.get_work_plan(project_id, plan["id"])["items"][0]["title"] == "Подготовить плату"
    job = (
        PluginJob.create(
            project_id=project_id,
            layer_id=str(uuid4()),
            target_representation_id=str(uuid4()),
            actor_principal_id=admin.id,
            capability="frames.binary-segment.v1",
            selection=FrameSelectionV1.rectangle(1, 1, 1, 1),
        )
        .transition(PluginJobState.STAGING)
        .transition(PluginJobState.RUNNING)
        .transition(PluginJobState.IMPORTING)
        .transition(PluginJobState.SUCCEEDED)
    )
    services.projections.save_plugin_job(job)
    choices = client.get(f"{path}/projects/{project_id}/execution-choices", headers=headers).json()
    assert [entry["id"] for entry in choices["jobs"]] == [job.id]
    task = tasks["Подготовить плату"]
    result = client.post(
        f"{path}/tasks/commands",
        json={
            **{key: task[key] for key in ("item_id", "plan_id", "project_id", "revision")},
            "operation": "link",
            "plugin_job_id": job.id,
        },
        headers={**headers, "Idempotency-Key": str(uuid4())},
    )
    assert result.status_code == 200, result.text
    linked = client.get(f"{path}/timeline", params=period, headers=headers).json()["tasks"]
    project_task = next(task for task in linked if task["project_id"] == project_id)
    assert project_task["linked"] == [{"kind": "job", "state": "succeeded", "at": job.finished_at.isoformat()}]
    assert project_task["reported_hours"] == 0
    response = client.get(f"{path}/timeline", params=period, headers={"Authorization": "Bearer other"})
    assert response.status_code == 200, response.text
    other_report = response.json()
    assert other_report["members"] == report["members"]
    assert [task["title"] for task in other_report["tasks"]] == ["Проверить документацию"]

    bundle = services.transport_create_work_plan(project_id, {"title": "Партия"}, CommandContext(admin.id, "batch", None))
    for title in ("Задача А", "Задача Б"):
        bundle = services.transport_mutate_work_plan(
            project_id, bundle["id"], {"operation": "add_item", "arguments": {"item": {"title": title}}},
            CommandContext(admin.id, str(uuid4()), bundle["revision"]),
        )
    request = {
        "project_id": project_id,
        "plan_id": bundle["id"],
        "item_ids": [row["id"] for row in bundle["items"]],
        "performer_id": employee.id,
        "revision": bundle["revision"],
    }
    uri = f"{path}/tasks/bulk-assign"
    key = str(uuid4())
    assert client.post(uri, json=request, headers={"Authorization": "Bearer other", "Idempotency-Key": key}).status_code == 403
    applied = client.post(uri, json=request, headers=headers | {"Idempotency-Key": key})
    assert applied.status_code == 200, applied.text
    assert applied.json()["changed"] == request["item_ids"]
    assert client.post(uri, json=request, headers=headers | {"Idempotency-Key": key}).json() == applied.json()
    visible = client.get(f"{path}/timeline", params=period, headers=headers).json()["tasks"]
    assert {row["title"] for row in visible if row["plan_id"] == bundle["id"]} == {"Задача А", "Задача Б"}


def test_postgres_employee_can_submit_only_own_department_task(database):
    from time import monotonic, sleep
    from fastapi.testclient import TestClient
    from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
    from kraken_server.app import SessionPrincipal, create_app

    services, accounts, admin, _ = database
    subjects = {str(admin.subject): admin}
    services.performer_store = PostgresPerformerStore(services.engine)
    performers = {}
    for name in ("irina", "viewer"):
        account = accounts.create_account(name, name, "password")
        person = Principal.local(subject=name, display_name=name, principal_id=account.account_id)
        services.identities.save(person)
        subjects[name] = person
        performers[name] = services.performer_store.create(
            Performer.create(
                name=name,
                color="#125644",
                principal_id=person.id,
            )
        )
    client = TestClient(
        create_app(
            services=services,
            account_store=accounts,
            session_resolver=lambda token: SessionPrincipal(str(subjects[token].id), "local", token),
        )
    )
    path = "/api/v1/department"

    def headers(user):
        return {"Authorization": f"Bearer {user}", "Idempotency-Key": str(uuid4())}

    for performer in performers.values():
        assert (
            client.put(f"{path}/members/{performer.id}", json={"included": True}, headers=headers("admin")).status_code
            == 204
        )
    capacity = f"{path}/members/{performers['irina'].id}/capacity"
    assert client.put(capacity, json={"hours": 6}, headers=headers("irina")).status_code == 403
    assert client.put(capacity, json={"hours": 6}, headers=headers("admin")).status_code == 204
    response = client.post(f"{path}/tasks", json={"title": "Подготовить стенд"}, headers=headers("admin"))
    assert response.status_code == 201, response.text
    task = response.json()
    assert client.get(f"{path}/my-tasks", headers=headers("irina")).json() == {"tasks": []}

    def command(user, operation, **fields):
        return client.post(
            f"{path}/tasks/commands", headers=headers(user), json={**task, "operation": operation, **fields}
        )

    response = command("admin", "schedule", performer_id=performers["irina"].id, estimated_hours=2.5)
    assert response.status_code == 200, response.text
    task = response.json()
    mine = client.get(f"{path}/my-tasks", headers=headers("irina")).json()["tasks"]
    assert [row["title"] for row in mine] == ["Подготовить стенд"]
    assert client.get(f"{path}/my-tasks", headers=headers("viewer")).json() == {"tasks": []}
    assert command("viewer", "start").status_code == 403
    assert command("viewer", "comment", comment="Чужая задача").status_code == 403
    response = command("irina", "comment", comment="Схема согласована")
    assert response.status_code == 200, response.text
    task = response.json()
    assert command("irina", "comment", comment="Упоминание от себя", mention_assignee=True).status_code == 403
    response = command("admin", "comment", comment="Уточнить результат", mention_assignee=True)
    assert response.status_code == 200, response.text
    task = response.json()
    response = command("irina", "start")
    assert response.status_code == 200, response.text
    task = response.json()
    response = command("irina", "log_time", hours=1.25, comment="Сборка")
    assert response.status_code == 200, response.text
    task = response.json()
    response = command("irina", "submit", hours=2.25)
    assert response.status_code == 200, response.text
    task = response.json()
    assert command("irina", "accept").status_code == 403
    response = command("admin", "accept")
    assert response.status_code == 200, response.text
    row = client.get(f"{path}/my-tasks", headers=headers("irina")).json()["tasks"][0]
    assert row["state"] == "accepted" and row["actual_hours"] == 2.25
    assert [comment["text"] for comment in row["comments"]] == ["Схема согласована", "Уточнить результат"]
    assert row["comments"][1]["mentioned_performer_id"] == performers["irina"].id
    assert [event["hours"] for event in row["events"] if event["action"] == "log_time"] == [1.25]
    task = response.json()
    assert command("irina", "archive").status_code == 403
    archived = command("admin", "archive")
    assert archived.status_code == 200, archived.text
    task = archived.json()
    assert client.get(f"{path}/my-tasks", headers=headers("irina")).json()["tasks"][0]["archived"]
    card_url = f"{path}/tasks/{task['item_id']}"
    card = client.get(card_url, headers=headers("irina"))
    assert card.status_code == 200 and card.json()["archived"]
    assert client.get(card_url, headers=headers("viewer")).status_code == 403
    assert client.get(card_url, headers=headers("admin")).json()["item_id"] == task["item_id"]
    restored = command("admin", "restore")
    assert restored.status_code == 200, restored.text

    from kraken_admin.application.accounts import set_department_manager

    url = f"{path}/timeline"
    now = datetime.now(UTC)
    params = {"start": (now - timedelta(days=1)).isoformat(), "end": now.isoformat()}
    viewer = subjects["viewer"]
    set_department_manager(accounts, "viewer", grant=True)
    assert client.get(url, params=params, headers=headers("viewer")).status_code == 200
    assert client.put(
        f"{path}/members/{performers['irina'].id}", json={"included": False}, headers=headers("viewer"),
    ).status_code == 403
    assert client.post(
        f"{path}/tasks", json={"title": "Распределить измерения"}, headers=headers("viewer"),
    ).status_code == 201
    late = client.post(f"{path}/tasks", json={
        "title": "Просроченная", "response_due_at": (now - timedelta(hours=2)).isoformat(),
        "planned_finish": (now + timedelta(days=1)).isoformat(),
    }, headers=headers("viewer")).json()
    automation = f"{path}/automation/overdue"
    assert client.get(automation, headers=headers("irina")).status_code == 403
    preview = client.get(automation, headers=headers("viewer")).json()
    row = next(entry for entry in preview["tasks"] if entry["item_id"] == late["item_id"])
    assert (row["status"], row["reason"]) == ("overdue", "assignment")
    escalation = {"revision": preview["revision"], "as_of": preview["as_of"]}
    request_headers = headers("viewer")
    applied = client.post(automation, json=escalation, headers=request_headers)
    assert applied.status_code == 200, applied.text
    assert applied.json()["changed"] == [late["item_id"]]
    assert client.post(automation, json=escalation, headers=request_headers).json() == applied.json()
    policy = f"{automation}/policy"
    assert client.put(policy, json={"enabled": True}, headers=headers("viewer")).status_code == 403
    waiting = client.post(f"{path}/tasks", json={
        "title": "Автоматическая просрочка", "planned_finish": (now - timedelta(hours=2)).isoformat(),
    }, headers=headers("viewer")).json()
    assert services.run_department_automation() == []
    assert client.put(policy, json={"enabled": True}, headers=headers("admin")).status_code == 204
    with client as running:
        deadline = monotonic() + 5
        status = None
        while monotonic() < deadline:
            rows = running.get(automation, headers=headers("viewer")).json()["tasks"]
            status = next(row["status"] for row in rows if row["item_id"] == waiting["item_id"])
            if status == "already_urgent":
                break
            sleep(0.03)
        assert status == "already_urgent"
    assert services.run_department_automation() == []
    assert client.put(policy, json={"enabled": False}, headers=headers("admin")).status_code == 204
    batch = [
        client.post(f"{path}/tasks", json={"title": name}, headers=headers("viewer")).json()
        for name in ("Комплект А", "Комплект Б")
    ]
    bulk_url = f"{path}/tasks/bulk-assign"
    bulk = {
        "item_ids": [row["item_id"] for row in batch],
        "performer_id": performers["irina"].id,
        "revision": batch[-1]["revision"],
    }
    assert client.post(bulk_url, json=bulk, headers=headers("irina")).status_code == 403
    response = client.post(bulk_url, json=bulk, headers=headers("viewer"))
    assert response.status_code == 200 and response.json()["changed"] == bulk["item_ids"]
    assert client.post(
        f"{path}/tasks", json={"title": "Чужой проект", "project_id": str(uuid4())}, headers=headers("viewer"),
    ).status_code == 403
    set_department_manager(accounts, "viewer", grant=False)
    assert client.get(url, params=params, headers=headers("viewer")).status_code == 403
    assert client.post(automation, json=escalation, headers=request_headers).status_code == 403
    actions = {entry["action"] for entry in accounts.administration_audit()
               if entry["target_account_id"] == viewer.id and entry["details"]["role"] == "department_manager"}
    assert actions == {"global_role.granted", "global_role.revoked"}


def test_department_ui_opens_queue_and_personal_actions(qtbot, tmp_path):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox
    from PyQt6.QtTest import QTest

    from kraken_hub.presentation.qt.department_panel import DepartmentPanel

    manager = Principal.local(subject="manager", display_name="Руководитель")
    worker = Principal.local(subject="worker", display_name="Ирина")
    employee = Performer.create(name="Ирина", color="#123456", principal_id=worker.id)
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    department.set_member(employee.id, True, actor=manager, at=datetime.now(UTC))
    department.add_task({"title": "Подготовить стенд"}, None, actor=manager, at=datetime.now(UTC), key="new")
    workers = set()

    def load(start, end):
        return {**department.timeline((employee,), (), start=start, end=end, now=datetime.now(UTC)), "projects": []}

    class Remote:
        def __init__(self, actor):
            self.actor = actor

        def department_timeline(self, start, end):
            return load(start, end)

        def department_my_tasks(self):
            now = datetime.now(UTC)
            return [
                task
                for task in load(now - timedelta(days=1), now + timedelta(days=7))["tasks"]
                if task["current_performer_id"] == employee.id
            ]

        def department_task_command(self, payload, *, idempotency_key):
            return department.command(
                payload,
                actor=self.actor,
                manager=self.actor == manager,
                at=datetime.now(UTC),
                key=idempotency_key,
                performer=employee if payload.get("performer_id") else None,
            )

    panel = DepartmentPanel(Remote(manager), workers)
    qtbot.addWidget(panel)
    panel.show()
    panel.refresh()
    qtbot.waitUntil(lambda: not workers)
    assert panel.queue.rowCount() == 1
    panel._open_queue(0)
    assert panel.action.currentData() == "schedule"

    def save(panel, *, assign=False):
        dialog = next(dialog for dialog in panel.findChildren(QDialog) if dialog.isVisible())
        if assign:
            selector = dialog.person
            selector.setCurrentIndex(selector.findData(employee.id))
            dialog.priority.setCurrentIndex(dialog.priority.findData(2))
            for checked, _edit in dialog.times.values():
                checked.setChecked(True)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    QTimer.singleShot(0, lambda: save(panel, assign=True))
    qtbot.mouseClick(panel.action_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not workers and panel.queue.rowCount() == 0)
    assert panel.report["tasks"][0]["priority"] == 2
    assert panel.calendar.rowCount() == 1
    panel.views.setCurrentWidget(panel.calendar)
    panel.resize(1100, 650)
    source_column = next(col for col in range(1, panel.calendar.columnCount()) if panel.calendar.item(0, col))
    target_column = 2 if source_column == 1 else source_column - 1
    old = panel.report["tasks"][0]["planned_start"]
    QTimer.singleShot(0, lambda: save(panel))
    start_point = panel.calendar.visualItemRect(panel.calendar.item(0, source_column)).center()
    end_point = panel.calendar.visualRect(panel.calendar.model().index(0, target_column)).center()
    QTest.mousePress(panel.calendar.viewport(), Qt.MouseButton.LeftButton, pos=start_point)
    QTest.mouseMove(panel.calendar.viewport(), end_point)
    QTest.mouseRelease(panel.calendar.viewport(), Qt.MouseButton.LeftButton, pos=end_point)
    qtbot.waitUntil(lambda: not workers and panel.report["tasks"][0]["planned_start"] != old)
    assert panel.grab().save(str(tmp_path / "department-calendar.png"))
    panel.views.setCurrentWidget(panel.load)
    assert panel.grab().save(str(tmp_path / "department-workload.png"))

    mine = DepartmentPanel(Remote(worker), workers, personal=True)
    qtbot.addWidget(mine)
    mine.show()
    mine.refresh()
    qtbot.waitUntil(lambda: not workers and mine.tasks.count() == 1)
    mine.tasks.setCurrentRow(0)
    assert mine.action.currentData() == "start"
    assert mine.action.findData("accept") == -1
    QTimer.singleShot(0, lambda: save(mine))
    qtbot.mouseClick(mine.action_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not workers and mine.action.findData("submit") >= 0)
    mine.action.setCurrentIndex(mine.action.findData("comment"))

    def post_comment():
        dialog = next(dialog for dialog in mine.findChildren(QDialog) if dialog.isVisible())
        dialog.comment.setText("Схема на стенде")
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    QTimer.singleShot(0, post_comment)
    qtbot.mouseClick(mine.action_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not workers and "Схема на стенде" in mine.details.toPlainText())
    mine.action.setCurrentIndex(mine.action.findData("log_time"))

    def log_time():
        dialog = next(dialog for dialog in mine.findChildren(QDialog) if dialog.isVisible())
        dialog.hours.setValue(1.25)
        dialog.comment.setText("Сборка")
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    QTimer.singleShot(0, log_time)
    qtbot.mouseClick(mine.action_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not workers and "+1,25 ч" in mine.details.toPlainText())
    mine.views.setCurrentWidget(mine.inbox)
    assert "Схема на стенде" in {mine.inbox.items.item(i).toolTip().removeprefix("<qt>").removesuffix("</qt>")
                                 for i in range(mine.inbox.items.count())}
    inbox_item = next(mine.inbox.items.item(i) for i in range(mine.inbox.items.count())
                      if "Схема на стенде" in mine.inbox.items.item(i).toolTip())
    mine.inbox.items.itemActivated.emit(inbox_item)
    assert mine.views.currentIndex() == 0
    assert "Схема на стенде" in mine.details.toPlainText()
