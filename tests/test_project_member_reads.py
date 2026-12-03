"""Scoped identity reads keep membership and authorization independent of catalog size."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import sqlalchemy as sa
from fastapi.testclient import TestClient

from kraken_hub.composition.parts.revoke_project_role import RevokeProjectRoleMixin
from kraken_hub.infrastructure.remote.client import RemoteServerProjectService
from kraken_manager.domain.common import ProjectId
from kraken_manager.domain.identity import Performer, Principal, ProjectRole, ProjectRoleAssignment
from kraken_manager.infrastructure.auth.identity_store import LocalIdentityAclStore
from kraken_manager.infrastructure.auth.performer_store import LocalSQLitePerformerStore
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.services import CommandContext, InMemoryServerServices

pytest_plugins = ["tests.test_admin_project_workflows"]


def _forbid_global(*_args, **_kwargs):
    raise AssertionError("global catalog or per-member role read")


def _seed(store, project_id, owner):
    member = Principal.local(subject="member", display_name="Member")
    inactive = replace(Principal.local(subject="inactive", display_name="Inactive"), active=False)
    revoked = Principal.local(subject="revoked", display_name="Revoked")
    foreign = Principal.local(subject="foreign", display_name="Foreign")
    for person in (member, inactive, revoked, foreign):
        store.save(person)
    for person in (member, inactive, revoked):
        store.assign(
            ProjectRoleAssignment.create(
                project_id=project_id,
                principal_id=person.id,
                role=ProjectRole.VIEWER,
                assigned_by=owner.id,
            )
        )
    store.assign(
        ProjectRoleAssignment.create(
            project_id=project_id,
            principal_id=member.id,
            role=ProjectRole.CORRECTOR,
            assigned_by=owner.id,
        )
    )
    store.revoke(project_id, revoked.id, ProjectRole.VIEWER)
    return member, inactive, foreign


def test_sqlite_members_are_scoped_deduplicated_and_one_query(tmp_path, monkeypatch):
    store = LocalIdentityAclStore(tmp_path / "identity.sqlite3")
    project_id = ProjectId(str(uuid4()))
    owner = Principal.local(subject="owner", display_name="Owner")
    store.save(owner)
    member, inactive, foreign = _seed(store, project_id, owner)
    store.assign(
        ProjectRoleAssignment.create(
            project_id=ProjectId(str(uuid4())),
            principal_id=foreign.id,
            role=ProjectRole.VIEWER,
            assigned_by=owner.id,
        )
    )
    service = object.__new__(RevokeProjectRoleMixin)
    service.identities = store
    monkeypatch.setattr(store, "list", _forbid_global)
    monkeypatch.setattr(store, "roles_for", _forbid_global)
    queries = []
    connect = store._connect

    @contextmanager
    def traced():
        with connect() as connection:
            connection.set_trace_callback(queries.append)
            yield connection

    monkeypatch.setattr(store, "_connect", traced)
    for include_inactive, expected in ((False, (member,)), (True, (inactive, member))):
        queries.clear()
        assert service.list_project_principals(project_id, include_inactive=include_inactive) == expected
        assert len(queries) == 1
        assert "project_id=" in queries[0]
        assert " IN (" in queries[0]
    assert store.list_for_project(ProjectId(str(uuid4()))) == ()


def test_postgres_members_http_and_session_are_scoped(database, monkeypatch):
    server, accounts, owner, _ = database
    project = server.create_project(
        {"name": "Members", "width": 1, "height": 1}, CommandContext(str(owner.id), "members", None)
    )
    project_id = ProjectId(project["project_id"])
    member, inactive, foreign = _seed(server.identities, project_id, owner)
    monkeypatch.setattr(server, "list_principals", _forbid_global)
    monkeypatch.setattr(server, "project_ids_for_principal", _forbid_global)
    monkeypatch.setattr(server, "project_roles", _forbid_global)
    monkeypatch.setattr(server.identities, "list", _forbid_global)
    monkeypatch.setattr(accounts, "list_accounts", _forbid_global)
    app = create_app(
        services=server,
        session_resolver=lambda token: SessionPrincipal(token, "local", token),
    )
    queries = []
    requests = []

    def capture(_connection, _cursor, statement, _parameters, _context, _many):
        if statement.lstrip().upper().startswith("SELECT"):
            queries.append(statement)

    sa.event.listen(server.engine, "before_cursor_execute", capture)
    try:
        with TestClient(app) as client:
            remote = object.__new__(RemoteServerProjectService)

            def call(method, path):
                requests.append((method, path))
                response = client.request(method, path, headers={"Authorization": f"Bearer {owner.id}"})
                assert response.status_code == 200, response.text
                return response.json()

            remote._call = call
            monkeypatch.setattr(remote, "list_principals", _forbid_global)
            monkeypatch.setattr(remote, "project_roles", _forbid_global)
            for include_inactive, expected in (
                (False, {owner.id, member.id}),
                (True, {owner.id, member.id, inactive.id}),
            ):
                queries.clear()
                requests.clear()
                result = remote.list_project_principals(project_id, include_inactive=include_inactive)
                assert {person.id for person in result} == expected
                assert len(result) == len(expected)
                assert len(requests) == 1
                identity_reads = [sql for sql in queries if "FROM principals" in sql or "FROM project_acl" in sql]
                assert len(identity_reads) == 2  # One scoped ACL authorization and one membership read.
                assert all("project_id" in sql and "WHERE" in sql for sql in identity_reads)
            path = f"/api/v1/projects/{project_id}/principals"
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"Authorization": f"Bearer {foreign.id}"}).status_code == 403
            session = client.get("/api/v1/session", headers={"Authorization": f"Bearer {owner.id}"})
            assert session.status_code == 200
            assert session.json()["display_name"] == owner.display_name
            role_map = remote.project_roles_by_principal(project_id)
            creator, assignments = remote.project_role_assignments(project_id)
            assert creator == str(owner.id)
            assert set(assignments) == {
                (str(owner.id), ProjectRole.MAINTAINER, str(owner.id)),
                (str(member.id), ProjectRole.VIEWER, str(owner.id)),
                (str(member.id), ProjectRole.CORRECTOR, str(owner.id)),
                (str(inactive.id), ProjectRole.VIEWER, str(owner.id)),
            }
            assert role_map[str(member.id)] == frozenset({ProjectRole.VIEWER, ProjectRole.CORRECTOR})
            assert str(foreign.id) not in role_map
            monkeypatch.setattr(server, "list_projects", _forbid_global)
            response = client.get("/api/v1/projects", headers={"Authorization": f"Bearer {owner.id}"})
            assert response.status_code == 200
            assert [item["project_id"] for item in response.json()["items"]] == [str(project_id)]
            assert client.get("/api/v1/projects", headers={"Authorization": f"Bearer {foreign.id}"}).json() == {
                "items": []
            }
            from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore

            server.performer_store = PostgresPerformerStore(server.engine)
            linked = server.performer_store.create(
                Performer.create(
                    name="Linked",
                    color="#123456",
                    principal_id=member.id,
                )
            )
            manual = server.performer_store.create(Performer.create(name="Manual", color="#123456"))
            assert remote.list_performers(principal_ids=(str(member.id),)) == (linked,)
            assert remote.list_performers(performer_ids=(str(manual.id),)) == (manual,)
            assert remote.get_performer(manual.id) == manual
            assert remote.list_performers(principal_ids=(str(foreign.id),)) == ()
            assert set(remote.list_performers()) == {linked, manual}
            assert server.principal_has_project_access(str(uuid4()), str(owner.id)) is False
            assert server.principal_has_project_access("invalid", str(owner.id)) is False
            server.identities.revoke(project_id, owner.id, ProjectRole.MAINTAINER)
            assert client.get(path, headers={"Authorization": f"Bearer {owner.id}"}).status_code == 403
    finally:
        sa.event.remove(server.engine, "before_cursor_execute", capture)


def test_session_point_lookup_preserves_account_only_profile(database):
    server, accounts, _owner, _ = database
    account = accounts.create_account("accountonly", "Account Only", "password")
    server.accounts = accounts
    person = server.get_principal(account.account_id)
    assert person["display_name"] == "Account Only"
    assert person["active"] is True
    assert server.get_principal(str(uuid4())) is None
    assert server.get_principal("invalid") is None
    project = server.create_project(
        {"name": "Account member", "width": 1, "height": 1},
        CommandContext(str(_owner.id), "account-member", None),
    )
    server.identities.assign(
        ProjectRoleAssignment.create(
            project_id=ProjectId(project["project_id"]),
            principal_id=account.account_id,
            role=ProjectRole.VIEWER,
            assigned_by=_owner.id,
        )
    )
    accounts.grant_global_role(account.account_id, "server_admin")
    members = server.list_project_principals(project["project_id"])
    found = next(person for person in members if person["principal_id"] == account.account_id)
    assert found["display_name"] == "Account Only"
    assert found["system_roles"] == ["server_admin"]


def test_memory_membership_and_session_do_not_list_principals(monkeypatch):
    server = InMemoryServerServices()
    owner = str(uuid4())
    project = server.create_project({"name": "Example", "width": 1, "height": 1}, CommandContext(owner, "one", None))
    monkeypatch.setattr(server, "list_principals", _forbid_global)
    app = create_app(services=server, session_resolver=lambda token: SessionPrincipal(owner, "local", token))
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer owner"}
        result = client.get(f"/api/v1/projects/{project['project_id']}/principals", headers=headers)
        assert result.status_code == 200
        assert [person["principal_id"] for person in result.json()["items"]] == [owner]
        assert client.get("/api/v1/session", headers=headers).json()["principal_id"] == owner


def test_catalog_member_read_requires_scoped_backend():
    from kraken_hub.composition.catalog import DualCatalogService

    catalog = object.__new__(DualCatalogService)
    calls = []
    backend = SimpleNamespace(
        list_principals=_forbid_global,
        list_project_principals=lambda project, **kw: calls.append((project, kw)) or (),
    )
    catalog._backend = lambda _project: backend
    assert catalog.list_project_principals("project", include_inactive=True) == ()
    assert calls == [("project", {"include_inactive": True})]


def test_embedded_role_read_routes_through_catalog_and_uses_creation_event(tmp_path):
    from kraken_hub.composition import EmbeddedProjectService
    from kraken_hub.composition.catalog import DualCatalogService
    from kraken_manager.domain.project import GridOrientation

    service = EmbeddedProjectService(tmp_path / "data")
    owner = service.create_initial_account("owner", "Owner", "").principal
    project = service.create_project(
        principal=owner, name="Roles", width=1, height=1,
        orientation=GridOrientation.Y_DOWN, idempotency_key="new",
    )
    member, inactive, _ = _seed(service.identities, project.id, owner)
    service.identities.revoke(project.id, owner.id, ProjectRole.MAINTAINER)
    catalog = DualCatalogService(service)
    creator, assignments = catalog.project_role_assignments(project.id)
    assert creator == str(owner.id)
    assert set(assignments) == {
        (str(member.id), ProjectRole.VIEWER, str(owner.id)),
        (str(member.id), ProjectRole.CORRECTOR, str(owner.id)),
        (str(inactive.id), ProjectRole.VIEWER, str(owner.id)),
    }


def test_memory_role_read_distinguishes_creator_and_current_grants():
    server = InMemoryServerServices()
    owner, delegate, worker = (str(uuid4()) for _ in range(3))
    project = server.create_project({"name": "Roles", "width": 1, "height": 1}, CommandContext(owner, "new", None))
    project_id = project["project_id"]
    server.assign_project_role(project_id, delegate, "maintainer", CommandContext(owner, "delegate", 0))
    server.assign_project_role(project_id, worker, "viewer", CommandContext(delegate, "worker", 0))
    server.revoke_project_role(project_id, worker, "viewer", CommandContext(owner, "remove", 1))
    server.assign_project_role(project_id, worker, "viewer", CommandContext(owner, "reassign", 2))
    app = create_app(services=server, session_resolver=lambda token: SessionPrincipal(token, "local", token))
    with TestClient(app) as client:
        path = f"/api/v1/projects/{project_id}/role-assignments"
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": f"Bearer {uuid4()}"}).status_code == 403
        response = client.get(path, headers={"Authorization": f"Bearer {owner}"})
        assert response.status_code == 200
        remote = object.__new__(RemoteServerProjectService)
        remote._call = lambda method, url: client.request(method, url, headers={"Authorization": f"Bearer {owner}"}).json()
        creator, assignments = remote.project_role_assignments(project_id)
        assert creator == owner
        assert set(assignments) == {
            (owner, ProjectRole.MAINTAINER, owner),
            (delegate, ProjectRole.MAINTAINER, owner),
            (worker, ProjectRole.VIEWER, owner),
        }
        del server._granted_by[(project_id, worker, "viewer")]
        creator, assignments = remote.project_role_assignments(project_id)
        assert creator == owner
        assert (worker, ProjectRole.VIEWER, None) in assignments


def test_sqlite_performer_filters_preserve_manual_and_archived_lookup(tmp_path):
    database = tmp_path / "people.sqlite3"
    identities = LocalIdentityAclStore(database)
    principal = Principal.local(subject="worker", display_name="Worker")
    identities.save(principal)
    store = LocalSQLitePerformerStore(database)
    linked = store.create(Performer.create(name="Linked", color="#123456", principal_id=principal.id))
    manual = store.create(Performer.create(name="Manual", color="#123456"))
    archived = store.archive(linked.id)
    assert store.list(principal_ids=(str(principal.id),)) == ()
    assert store.list(principal_ids=(str(principal.id),), include_archived=True) == (archived,)
    assert store.list(performer_ids=(str(manual.id),)) == (manual,)
    assert store.list(principal_ids=(str(principal.id),), performer_ids=(str(manual.id),)) == ()
    assert store.list(principal_ids=()) == ()
    assert store.list(performer_ids=()) == ()
    assert store.list() == (manual,)
    assert store.get(archived.id) == archived


def test_remote_performer_filters_batch_and_empty_does_not_widen():
    from urllib.parse import parse_qs, urlsplit

    remote = object.__new__(RemoteServerProjectService)
    calls = []
    remote._call = lambda method, path: calls.append((method, path)) or {"items": []}
    assert remote.list_performers(principal_ids=()) == ()
    assert calls == []
    identifiers = tuple(str(uuid4()) for _ in range(81))
    assert remote.list_performers(performer_ids=identifiers, include_archived=True) == ()
    assert len(calls) == 2
    assert [len(parse_qs(urlsplit(path).query)["performer_id"]) for _, path in calls] == [80, 1]


def test_my_work_with_no_linked_performer_does_not_read_all_work(qtbot):
    from kraken_hub.presentation.qt.parts.my_work_panel import _my_work_panel

    principal = Principal.local(subject="worker", display_name="Worker")
    calls = []
    service = SimpleNamespace(
        list_projects=lambda **kw: (),
        list_performers=lambda **kw: calls.append(kw) or (),
        review_batches=lambda: (),
        plugin_jobs=lambda **kw: (),
        work_orders=_forbid_global,
    )
    panel = _my_work_panel(service, SimpleNamespace(principal=principal), SimpleNamespace())
    qtbot.addWidget(panel)
    panel.show()
    assert calls == [{"include_archived": True, "principal_ids": (str(principal.id),)}]
