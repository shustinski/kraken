"""Narrow read semantics for job progress, host observations and administrator tables."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import sqlalchemy as sa
from fastapi.testclient import TestClient

from kraken_admin.application.accounts import account_rows, maintainer_rows
from kraken_manager.application.reporting import ActivityRecord, ReportFilters, ReportService
from kraken_manager.domain.common import ProjectId
from kraken_manager.domain.identity import ProjectRole, ProjectRoleAssignment
from kraken_manager.infrastructure.filesystem._codec import encode_model
from kraken_server.agent_gateway import PostgresAgentGateway
from kraken_server.app import create_app
from kraken_server.persistent_services_parts.statistics import StatisticsMixin
from kraken_server.services import InMemoryServerServices

pytest_plugins = ["tests.test_admin_project_workflows"]


def _forbidden(*_args, **_kwargs):
    raise AssertionError("broad or repeated lookup")


def test_single_job_http_progress_does_not_read_every_job():
    calls = []
    project_id, job_id = str(uuid4()), str(uuid4())
    backend = InMemoryServerServices()
    backend.get_plugin_job = lambda project, job: {"id": job, "progress": 0.2}
    gateway = SimpleNamespace(
        project_execution_states=_forbidden,
        job_execution_state=lambda project, job: calls.append((project, job)) or {"progress": {"fraction": 0.7}},
    )
    with TestClient(create_app(services=backend, development=True, agent_gateway=gateway)) as client:
        response = client.get(
            f"/api/v1/projects/{project_id}/jobs/{job_id}", headers={"Authorization": "Bearer developer"}
        )
    assert response.status_code == 200
    assert response.json()["progress"] == 0.7
    assert calls == [(project_id, job_id)]


def test_statistics_reads_through_end_but_preserves_earlier_history():
    project_id = ProjectId(str(uuid4()))
    start = datetime(2026, 1, 2, tzinfo=UTC)
    end = start + timedelta(days=1)

    def event(identifier, recorded_at, kind, **payload):
        return SimpleNamespace(
            event_id=identifier,
            project_id=project_id,
            recorded_at=recorded_at,
            event_type=kind,
            payload=payload,
        )

    events = (
        event("prior", start - timedelta(days=1), "frame.vectorized", layer_id="layer", frame_id="frame"),
        event("again", start, "frame.vectorized", layer_id="layer", frame_id="frame"),
        event("new", end, "frame.vectorized", layer_id="layer", frame_id="new"),
        event("future", end + timedelta(seconds=1), "frame.vectorized", layer_id="layer", frame_id="future"),
    )
    calls = []

    def read(project, *, after_position, limit, end):
        calls.append((project, after_position, limit, end))
        return tuple(
            (index, item) for index, item in enumerate(events, 1) if index > after_position and item.recorded_at <= end
        )[:2]

    service = StatisticsMixin()
    service.projections = SimpleNamespace(get_project=lambda _id: SimpleNamespace(id=project_id))
    service.events = SimpleNamespace(list_project_events=read)
    report = service.statistics(str(project_id), start=start, end=end)
    expected = ReportService().aggregate(
        (ActivityRecord.from_event(item) for item in events),
        ReportFilters(start, end, project_ids=frozenset((str(project_id),))),
    )
    assert report["metrics"] == encode_model(expected)
    assert report["metrics"]["values"]["unique_first_vectorized_frames"] == 1
    assert report["metrics"]["values"]["vectorization_operations"] == 2
    assert [call[1] for call in calls] == [0, 2, 3]
    assert all(call[3] == end for call in calls)


def test_admin_account_table_batches_global_roles():
    calls = []
    account = SimpleNamespace(account_id="one", username="user", display_name="User", enabled=False, created_at="now")
    store = SimpleNamespace(
        list_accounts=lambda **kw: calls.append(("accounts", kw)) or (account,),
        global_roles_by_account=lambda: calls.append(("roles", {})) or {"one": frozenset({"server_admin"})},
        global_roles_for=_forbidden,
    )
    rows = account_rows(store)
    assert rows[0]["system_roles"] == ["server_admin"]
    assert rows[0]["enabled"] is False
    assert calls == [("roles", {}), ("accounts", {"include_disabled": True})]


def test_admin_role_table_loads_each_member_once():
    project_id, principal_id = str(uuid4()), str(uuid4())
    assignments = tuple(
        ProjectRoleAssignment.create(
            project_id=ProjectId(project_id),
            principal_id=principal_id,
            role=role,
            assigned_by=principal_id,
        )
        for role in (ProjectRole.VIEWER, ProjectRole.MAINTAINER)
    )
    calls = []
    identities = SimpleNamespace(
        assignments_for=lambda project: assignments,
        list_for_project=lambda project, **kw: (
            calls.append((project, kw))
            or (SimpleNamespace(id=principal_id, subject="user", display_name="Disabled User"),)
        ),
        get=_forbidden,
    )
    rows = maintainer_rows(SimpleNamespace(identities=identities), project_id)
    assert len(rows) == 2
    assert all(row["display_name"] == "Disabled User" for row in rows)
    assert calls == [(ProjectId(project_id), {"include_inactive": True})]


def test_postgres_job_snapshot_and_latest_host_observation_are_bounded(database):
    server, accounts, owner, _ = database
    gateway = PostgresAgentGateway(server.engine, None, None)
    project_id = str(uuid4())
    now = datetime.now(UTC)
    rows = []
    for index in range(12):
        received = now - timedelta(seconds=300 - index)
        rows.append(
            {
                "job_id": str(uuid4()),
                "project_id": project_id,
                "state": "completed",
                "payload": {},
                "lease_attempts": 1,
                "created_at": received,
                "updated_at": received,
                "execution_state": {"progress": {"fraction": index / 12}},
                "telemetry": {
                    "received_at": received.isoformat(),
                    "sample": {"host_id": "host-a", "cpu_percent": index},
                },
            }
        )
    rows.append(
        {
            **rows[-1],
            "job_id": str(uuid4()),
            "telemetry": {
                "received_at": now.isoformat(),
                "sample": {"host_id": "host-b", "cpu_percent": 99},
            },
        }
    )
    with server.engine.begin() as connection:
        connection.execute(gateway.jobs.insert(), rows)
    queries = []

    def trace(_connection, _cursor, statement, _parameters, _context, _many):
        queries.append(statement)

    sa.event.listen(server.engine, "before_cursor_execute", trace)
    try:
        assert gateway.job_execution_state(project_id, rows[0]["job_id"]) == rows[0]["execution_state"]
        assert len(queries) == 1
        assert "background_jobs.job_id =" in queries[0]
        assert "background_jobs.project_id =" in queries[0]
        assert gateway.job_execution_state(str(uuid4()), rows[0]["job_id"]) == {}
        queries.clear()
        observations = gateway.host_observations()
        assert len(queries) == 1
        assert "DISTINCT ON" in queries[0]
        assert [item["sample"]["cpu_percent"] for item in observations] == [11, 99]
        assert [item["stale"] for item in observations] == [True, False]
        queries.clear()
        assert accounts.global_roles_by_account()[str(owner.id)] == frozenset({"server_admin"})
        assert len(queries) == 1
    finally:
        sa.event.remove(server.engine, "before_cursor_execute", trace)
