from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from kraken_hub.application.profile_activity import load_activity
from kraken_manager.application.department_work import DepartmentWork
from kraken_manager.domain.identity import Performer, Principal, Permission
from kraken_manager.infrastructure.filesystem import FilesystemEventStore


NOW = datetime(2026, 12, 7, tzinfo=UTC)


def test_activity_uses_backend_identity_scopes_deduplicates_and_limits():
    local, remote = NS(id="local-user"), NS(id="remote-user")
    projects = [{"id": "local", "name": "Локальный"}, {"id": "remote", "name": "Серверный"},
                {"id": "denied", "name": "Закрытый"}]
    calls = []

    def orders(*, projects):
        pid = projects[0].id
        calls.append(pid)
        return (NS(id=pid + "-order", project_id=pid, layer_id="layer", kind="vectorize",
                   assignee_id=pid + "-performer", created_by=pid + "-user", updated_at=NOW,
                   state="issued", related_batch_id="review", related_job_id="job"),)

    def history(pid, principal):
        assert principal.id == pid + "-user"
        return tuple(NS(actor=NS(principal_id=principal.id), event_type="LayerRenamed", payload={"layer_id": "layer"},
                        recorded_at=NOW + timedelta(minutes=index)) for index in range(5))

    service = NS(
        project_session_principal=lambda pid, principal: remote if pid == "remote" else principal,
        project_permissions=lambda pid, principal: () if pid == "denied" else (Permission.VIEW_PROJECT,),
        list_project_performers=lambda pid, **kw: (NS(id=pid + "-performer", principal_id=pid + "-user"),),
        list_layers=lambda pid, **kw: (NS(id="layer", name="Металл"),), work_orders=orders,
        review_batches=lambda **kw: (NS(id="review", project_id=kw["projects"][0].id),),
        plugin_jobs=lambda **kw: (NS(id="job", project_id=kw["projects"][0].id),), recent_own_history=history,
    )
    service.remote = NS(**vars(service), current_principal=lambda: remote)
    service.is_remote_project = lambda pid: pid == "remote"
    result = load_activity(service, NS(principal=local), projects)
    assert calls == ["local", "remote"]
    assert len(result["assigned"]) == len(result["issued"]) == 2
    assert {row["target_id"] for row in result["assigned"]} == {"local-order", "remote-order"}
    assert result["assigned"][0]["title"] == "Векторизация — Металл"
    assert len(result["recent"]) == 5
    assert result["recent"][0]["time"] == (NOW + timedelta(minutes=4)).isoformat()
    assert all(row["target_kind"] == "layer" and row["title"] == "Переименован слой — Металл"
               for row in result["recent"])


def test_department_activity_has_no_date_window_and_honors_current_visibility(tmp_path):
    manager = Principal.local(subject="manager", display_name="Руководитель")
    worker = Principal.local(subject="worker", display_name="Сотрудник")
    other = Principal.local(subject="other", display_name="Другой")
    performer = Performer.create(name="Сотрудник", color="#123456", principal_id=worker.id)
    department = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    old = NOW - timedelta(days=400)
    department.set_member(performer.id, True, actor=manager, at=old)
    item = department.add_task({"title": "Давняя задача", "performer_id": performer.id},
                               performer, actor=manager, at=old, key="task")
    load_stream = department.events.load_stream
    def reject_plan_history(stream_id, **kwargs):
        assert not stream_id.startswith("work-plan:"), "Profile must not decode all plan snapshots"
        return load_stream(stream_id, **kwargs)
    department.events.load_stream = reject_plan_history
    assigned = department.profile_activity(actor=worker, manager=False, performer=performer)
    assert [row["item_id"] for row in assigned["assigned"]] == [item["item_id"]]
    issued = department.profile_activity(actor=manager, manager=True, performer=None)
    assert issued["issued"][0]["title"] == "Давняя задача"
    assert issued["recent"][0]["item_id"] == item["item_id"]
    assert department.profile_activity(actor=other, manager=False, performer=None) == {
        "assigned": [], "issued": [], "recent": [],
    }
    assert not department.profile_activity(actor=manager, manager=False, performer=None)["issued"]
    department.set_member(performer.id, False, actor=manager, at=NOW)
    assert not department.profile_activity(actor=worker, manager=False, performer=performer)["assigned"]


def test_filesystem_own_events_filter_before_decode_and_limit(tmp_path):
    store = FilesystemEventStore(tmp_path, "project")
    store.append("events", expected_revision=0, events=[
        {"event_id": str(uuid4()), "event_type": "LayerRenamed", "payload": {},
         "actor": {"principal_id": "me" if index % 2 == 0 else "other"},
         "recorded_at": (NOW + timedelta(minutes=index)).isoformat()}
        for index in range(30)
    ])
    rows = store.recent_actor_events("me")
    assert len(rows) == 5
    assert [row.global_position for row in rows] == [29, 27, 25, 23, 21]
    assert store.recent_actor_events("absent") == ()


def test_server_own_history_ignores_spoofed_actor_and_denies_nonmember():
    from fastapi.testclient import TestClient
    from kraken_server.app import SessionPrincipal, create_app
    from kraken_server.services import InMemoryServerServices

    backend = InMemoryServerServices()
    backend.get_project = lambda pid: {"project_id": pid}
    backend.principal_has_project_access = lambda pid, principal: pid == "visible" and principal == "me"
    backend._events["visible"] = [
        {"event_id": str(index), "actor": {"principal_id": "me" if index % 2 else "other"},
         "recorded_at": (NOW + timedelta(minutes=index)).isoformat()} for index in range(20)
    ]
    client = TestClient(create_app(services=backend, session_resolver=lambda token: SessionPrincipal("me", "local", "me")))
    headers = {"Authorization": "Bearer token"}
    response = client.get("/api/v1/projects/visible/history/recent-own?principal_id=other", headers=headers)
    assert response.status_code == 200
    assert [row["event_id"] for row in response.json()["items"]] == ["19", "17", "15", "13", "11"]
    assert client.get("/api/v1/projects/denied/history/recent-own", headers=headers).status_code == 403


def test_remote_recent_history_is_one_bounded_self_request():
    from kraken_hub.infrastructure.remote.parts.submit_plugin_job import SubmitPluginJobMixin

    client = SubmitPluginJobMixin()
    calls = []
    client._call = lambda *args: calls.append(args) or {"items": []}
    assert client.recent_own_history("project", NS(id="local-other")) == ()
    assert calls == [("GET", "/api/v1/projects/project/history/recent-own")]


def test_fresh_remote_identity_and_nested_history_target():
    principal = NS(id="actual")
    order = NS(id="order", project_id="server", layer_id="layer", kind="vectorize", assignee_id="person",
               created_by="actual", updated_at=NOW, state="issued", related_batch_id="", related_job_id="")
    calls = []
    remote = NS(current_principal=lambda: calls.append("session") or principal)
    service = NS(
        remote=remote, is_remote_project=lambda pid: True,
        project_session_principal=lambda pid, principal: NS(id="stale"),
        project_permissions=lambda *args: (Permission.VIEW_PROJECT,),
        list_project_performers=lambda *args, **kw: (NS(id="person", principal_id="actual"),),
        list_layers=lambda *args, **kw: (NS(id="layer", name="Металл"),),
        work_orders=lambda **kw: (order,), review_batches=lambda **kw: (), plugin_jobs=lambda **kw: (),
        recent_own_history=lambda pid, actor: (NS(
            actor=NS(principal_id="actual"), event_type="WorkOrderRecordedV1", recorded_at=NOW,
            payload={"operation": "issue:order", "work_order": {"id": "order", "layer_id": "layer"}},
        ),),
    )
    for name, method in vars(service).items():
        if name not in {"remote", "is_remote_project", "project_session_principal"}:
            setattr(remote, name, method)
    result = load_activity(service, NS(principal=NS(id="local")), [{"id": "server", "name": "Сервер"}])
    assert calls == ["session"]
    assert len(result["assigned"]) == len(result["issued"]) == 1
    assert result["recent"][0]["target_kind"] == "work_order"
    assert result["recent"][0]["target_id"] == "order"
    assert result["recent"][0]["title"] == "Выдана работа — Металл"


def test_nested_plan_action_has_exact_task_navigation_and_missing_target_disabled():
    from kraken_hub.application.profile_activity import _event_row
    event = NS(event_type="work_plan.add_item", recorded_at=NOW,
               payload={"plan": {"id": "plan"}, "command": {"arguments": {"item_id": "task"}}})
    project = {"id": "project", "name": "Проект", "source": "remote"}
    row = _event_row(project, event, {}, {("planned_work", "plan:task"): NS(title="Собрать стенд")})
    assert (row["target_kind"], row["target_id"], row["plan_id"], row["source"]) == (
        "planned_work", "task", "plan", "remote",
    )
    assert row["title"] == "Создана задача — Собрать стенд"
    assert _event_row(project, event, {}, {})["target_kind"] == ""


def test_remote_account_change_with_no_projects_suppresses_department():
    remote = NS(current_principal=lambda: NS(id="new-account"),
                department_profile_activity=lambda: pytest.fail("Must not mix accounts"))
    result = load_activity(NS(remote=remote), NS(principal=NS(id="local")), [], remote_principal_id="old-account")
    assert len(result["warnings"]) == 1
    remote.current_principal = lambda: pytest.fail("Offline identity should skip remote reads")
    assert load_activity(NS(remote=remote), NS(principal=NS(id="local")), [], remote_principal_id="")["recent"] == []


def test_department_profile_http_uses_authenticated_identity_and_roles():
    from fastapi.testclient import TestClient
    from kraken_server.app import SessionPrincipal, create_app
    from kraken_server.services import InMemoryServerServices

    backend = InMemoryServerServices()
    backend.department_timeline = lambda *args, **kw: None
    calls = []
    backend.department_profile_activity = lambda pid, **kw: calls.append((pid, kw)) or {
        "assigned": [], "issued": [], "recent": [],
    }
    client = TestClient(create_app(services=backend, session_resolver=lambda token: SessionPrincipal("me", "local", "me")))
    response = client.get("/api/v1/department/profile-activity?manager=true&principal_id=other",
                          headers={"Authorization": "Bearer token"})
    assert response.status_code == 200
    assert calls == [("me", {"manager": False})]


def test_department_failure_is_reported_without_losing_project_results():
    from kraken_hub.application.remote_error import RemoteServerError

    def failed():
        raise RemoteServerError("offline")

    result = load_activity(NS(remote=NS(department_profile_activity=failed)), NS(principal=NS(id="me")), [])
    assert len(result["warnings"]) == 1 and "offline" not in result["warnings"][0]


def test_source_routing_does_not_require_cached_catalog_or_remote_roles():
    principal = NS(id="actual")
    calls = []
    remote = NS(
        current_principal=lambda: principal,
        list_performers=lambda **kw: (), list_layers=lambda *args, **kw: (),
        work_orders=lambda **kw: calls.append("orders") or (), review_batches=lambda **kw: (),
        plugin_jobs=lambda **kw: (), recent_own_history=lambda *args: (),
    )
    service = NS(remote=remote, local=NS(), is_remote_project=lambda pid: False)
    project = {"id": "newly-granted", "name": "Новый", "source": "remote", "principal_id": "actual"}
    assert load_activity(service, NS(principal=NS(id="local")), [project])["warnings"] == []
    assert calls == ["orders"]
    calls.clear()
    project["principal_id"] = "different-account"
    assert load_activity(service, NS(principal=NS(id="local")), [project])["warnings"]
    assert calls == []


def test_remote_session_outage_retains_local_rows_and_reports_warning():
    from kraken_hub.application.remote_error import RemoteServerError
    principal = NS(id="local", active=True)
    def unavailable():
        raise RemoteServerError("offline")
    local = NS(
        resolve_session=lambda token: principal, project_permissions=lambda *args: (Permission.VIEW_PROJECT,),
        list_performers=lambda **kw: (), list_layers=lambda *args, **kw: (), work_orders=lambda **kw: (),
        review_batches=lambda **kw: (), plugin_jobs=lambda **kw: (),
        recent_own_history=lambda *args: (NS(actor=NS(principal_id="local"), event_type="ProjectCreated",
                                               payload={}, recorded_at=NOW),),
    )
    result = load_activity(NS(local=local, remote=NS(current_principal=unavailable)),
                           NS(principal=principal, token="token"),
                           [{"id": "local", "name": "Мой проект", "source": "local"},
                            {"id": "remote", "name": "Сервер", "source": "remote"}])
    assert len(result["recent"]) == 1 and result["recent"][0]["project_id"] == "local"
    assert len(result["warnings"]) == 1


def test_postgres_department_personal_activity_uses_real_persisted_events():
    import os
    import sqlalchemy as sa
    from kraken_manager.infrastructure.postgres.event_store import PostgresEventStore

    url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Requires disposable PostgreSQL")
    engine = sa.create_engine(url)
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            schema = "profile_" + uuid4().hex
            connection.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
            connection.execute(sa.text(f'SET LOCAL search_path TO "{schema}"'))
            store = PostgresEventStore(engine, connection=connection)
            store.metadata.create_all(connection)
            manager = Principal.local(subject="manager", display_name="Руководитель")
            worker = Principal.local(subject="worker", display_name="Сотрудник")
            performer = Performer.create(name="Сотрудник", color="#123456", principal_id=worker.id)
            department = DepartmentWork(store)
            department.set_member(performer.id, True, actor=manager, at=NOW)
            item = department.add_task({"title": "Проверка PostgreSQL", "performer_id": performer.id},
                                      performer, actor=manager, at=NOW, key="profile-task")
            statements = []
            def capture(connection, cursor, statement, parameters, context, executemany):
                statements.append(statement)
            sa.event.listen(connection, "before_cursor_execute", capture)
            assert department.profile_activity(actor=manager, manager=True, performer=None)["issued"][0]["item_id"] == item["item_id"]
            sa.event.remove(connection, "before_cursor_execute", capture)
            assert sum(sql.startswith("SELECT domain_events.payload ") for sql in statements) == 1
            assert any("LIMIT" in sql and "ORDER BY" in sql and "updated_at" in sql for sql in statements)
            assert department.profile_activity(actor=worker, manager=False, performer=performer)["assigned"][0]["title"] == "Проверка PostgreSQL"
            assert not department.profile_activity(actor=manager, manager=False, performer=None)["issued"]
        finally:
            transaction.rollback()
    engine.dispose()


def test_postgres_actor_query_is_bounded_and_project_scoped():
    import os
    import sqlalchemy as sa
    from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
    from kraken_manager.infrastructure.postgres.event_store import PostgresEventStore

    url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Requires disposable PostgreSQL")
    engine = sa.create_engine(url)
    store = PostgresEventStore(engine, create_schema_for_tests=True)
    actor = Principal.local(subject="profile", display_name="Профиль")
    other = Principal.local(subject="other", display_name="Другой")
    project_id = str(uuid4())
    stream = "profile:" + str(uuid4())
    events = tuple(EventEnvelope.create(
        stream_id=stream, project_id=project_id, revision=index + 1, event_type="LayerRenamed",
        payload={"name": str(index)}, actor=ActorSnapshot.from_principal(actor if index % 2 else other),
        recorded_at=NOW + timedelta(minutes=index),
    ) for index in range(30))
    store.append(stream, expected_revision=0, events=events)
    statements = []
    def capture(connection, cursor, statement, parameters, context, executemany):
        statements.append(statement)
    sa.event.listen(engine, "before_cursor_execute", capture)
    try:
        found = store.recent_actor_events(project_id, str(actor.id))
        assert [event.payload["name"] for _, event in found] == ["29", "27", "25", "23", "21"]
        assert store.recent_actor_events(str(uuid4()), str(actor.id)) == ()
    finally:
        sa.event.remove(engine, "before_cursor_execute", capture)
        engine.dispose()
    assert len(statements) == 2
    assert all("LIMIT" in sql and "ORDER BY" in sql and "actor" in sql and "project_id" in sql for sql in statements)
