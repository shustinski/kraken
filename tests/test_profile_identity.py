"""Personal identity is scoped independently to each authenticated backend."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from kraken_hub.composition import EmbeddedProjectService
from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteServerProjectService
from kraken_manager.domain.identity import Principal
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.services import InMemoryServerServices


def test_identity_uses_authenticated_server_principal_and_hides_other_projects(tmp_path):
    from kraken_hub.application.profile_identity import load_identity

    local = EmbeddedProjectService(tmp_path / "local")
    session = local.create_initial_account("local-user", "Локальный пользователь", "")
    person = Principal.local(subject="remote-user", display_name="Серверный пользователь")
    stranger = Principal.local(subject="stranger", display_name="Посторонний")
    backend = InMemoryServerServices()
    visible, hidden = str(uuid4()), str(uuid4())
    backend._projects = {
        visible: {"project_id": visible, "name": "Доступный", "state": "active"},
        hidden: {"project_id": hidden, "name": "Чужой", "state": "active"},
    }
    backend._acl = {(visible, person.id): {"viewer"}, (hidden, stranger.id): {"admin"}}
    backend._known_principals.update((person.id, stranger.id))
    client = TestClient(
        create_app(services=backend, session_resolver=lambda token: SessionPrincipal(person.id, "local", "remote-user"))
    )

    class Http:
        def request(self, method, path, *, token, **kwargs):
            response = client.request(
                method, path, headers={"Authorization": f"Bearer {token}", **kwargs.get("headers", {})}
            )
            response.raise_for_status()
            return response.json()

    remote = RemoteServerProjectService(
        "https://user:secret@example.test:8443/base?token=hidden",
        auth=RemoteAuth("private-token", stranger),
        data_dir=tmp_path / "remote",
        http=Http(),
    )
    result = load_identity(SimpleNamespace(local=local, remote=remote), session)
    assert result["accounts"][0]["name"] == "Локальный пользователь"
    assert len(result["accounts"]) == 2
    assert result["projects"] == [
        {
            "id": visible,
            "source": "remote",
            "principal_id": str(person.id),
            "name": "Доступный",
            "location": "Сервер example.test:8443",
            "roles": ["Наблюдатель"],
            "permissions": ["Просмотр проекта", "Просмотр истории", "Экспорт статистики"],
        }
    ]
    assert all(account["groups"] == [] for account in result["accounts"])
    assert "private-token" not in str(result) and "secret" not in str(result) and "Чужой" not in str(result)
    assert client.get("/api/v1/principals/me/identity").status_code == 401
    remote.acting_role = "viewer"
    assert (
        load_identity(SimpleNamespace(local=local, remote=remote), session)["projects"][0]["acting_role"]
        == "Наблюдатель"
    )


def test_identity_rejects_expired_local_session(tmp_path):
    from kraken_hub.application.profile_identity import load_identity
    from kraken_manager.application.errors import AuthenticationRequiredError

    local = EmbeddedProjectService(tmp_path)
    session = local.create_initial_account("owner", "Владелец", "")
    with pytest.raises(AuthenticationRequiredError):
        load_identity(local, SimpleNamespace(token="expired", principal=session.principal))


def test_identity_route_returns_own_department_membership():
    person = str(uuid4())

    class Backend(InMemoryServerServices):
        def principal_department(self, principal_id):
            assert principal_id == person
            return True

    backend = Backend()
    backend._known_principals.add(person)
    client = TestClient(
        create_app(services=backend, session_resolver=lambda token: SessionPrincipal(person, "local", "me"))
    )
    response = client.get(
        "/api/v1/principals/me/identity?principal_id=other", headers={"Authorization": "Bearer session"}
    )
    assert response.status_code == 200
    assert response.json()["department_member"] is True
    assert response.json()["principal"]["principal_id"] == person


def test_local_projects_use_current_principal_roles(tmp_path):
    from kraken_hub.application.profile_identity import load_identity
    from kraken_manager.domain.project import GridOrientation

    local = EmbeddedProjectService(tmp_path)
    owner = local.create_initial_account("owner", "Владелец", "")
    local.accounts.create_account("reader", "Читатель", "")
    reader = local.login("reader", "")
    source, derived = tmp_path / "source", tmp_path / "derived"
    source.mkdir()
    derived.mkdir()
    project = local.create_project(
        principal=owner.principal,
        name="Локальный проект",
        width=1,
        height=1,
        orientation=GridOrientation.Y_DOWN,
        idempotency_key=str(uuid4()),
        source_root=source,
        derived_root=derived,
    )
    result = load_identity(local, reader)
    assert len(result["accounts"]) == 1
    assert result["accounts"][0]["name"] == "Читатель"
    assert result["projects"] == [
        {
            "id": str(project.id),
            "source": "local",
            "principal_id": str(reader.principal.id),
            "name": "Локальный проект",
            "location": "На этом компьютере",
            "roles": [],
            "permissions": ["Просмотр проекта", "Просмотр истории", "Экспорт статистики"],
        }
    ]


def test_batch_acl_query_excludes_other_users_and_revoked_roles():
    from datetime import UTC, datetime

    import sqlalchemy as sa

    from kraken_manager.infrastructure.postgres.identity_store import PostgresIdentityAclStore

    engine = sa.create_engine("sqlite://")
    store = PostgresIdentityAclStore(engine, create_schema_for_tests=True)
    person, other, first, second = (str(uuid4()) for _ in range(4))
    now = datetime.now(UTC)
    rows = [
        (first, person, "viewer", None),
        (second, person, "corrector", None),
        (first, person, "admin", now),
        (first, other, "admin", None),
    ]
    with engine.begin() as connection:
        connection.execute(
            store.acl.insert(),
            [
                {
                    "project_id": project,
                    "principal_id": principal,
                    "role": role,
                    "granted_by": other,
                    "granted_at": now,
                    "revoked_at": revoked,
                }
                for project, principal, role, revoked in rows
            ],
        )
    statements = []
    sa.event.listen(engine, "before_cursor_execute", lambda *args: statements.append(args[2]))
    assert store.roles_by_project_for(person) == {first: frozenset({"viewer"}), second: frozenset({"corrector"})}
    assert len(statements) == 1
    engine.dispose()


def test_identity_server_failure_keeps_local_account_and_safe_warning(tmp_path):
    from kraken_hub.application.profile_identity import load_identity
    from kraken_hub.infrastructure.remote.client import RemoteServerError

    local = EmbeddedProjectService(tmp_path)
    session = local.create_initial_account("owner", "Владелец", "")

    class Remote:
        def personal_identity(self):
            raise RemoteServerError("secret credential in server response", status=503)

    result = load_identity(SimpleNamespace(local=local, remote=Remote()), session)
    assert len(result["accounts"]) == 1
    assert result["warnings"]
    assert "secret" not in str(result)


@pytest.mark.parametrize("acting_role, expected", [(None, None), ("viewer", "viewer"), ("corrector", None)])
def test_profile_effective_rights_include_selected_assigned_role_only(acting_role, expected):
    person, project = str(uuid4()), str(uuid4())
    backend = InMemoryServerServices()
    backend._known_principals.add(person)
    backend._projects[project] = {"project_id": project, "name": "Проект", "state": "active"}
    backend._acl[(project, person)] = {"viewer", "sewer"}
    client = TestClient(
        create_app(services=backend, session_resolver=lambda token: SessionPrincipal(person, "local", "me"))
    )
    headers = {"Authorization": "Bearer session"}
    if acting_role:
        headers["X-Kraken-Role"] = acting_role
    response = client.get("/api/v1/principals/me/identity", headers=headers)
    assert response.status_code == 200
    row = response.json()["projects"][0]
    if expected is None:
        assert "acting_role" not in row
    else:
        assert row["acting_role"] == expected
    assert ("import_artifact" in row["permissions"]) == (acting_role is None)


def test_gitlab_profile_separates_permissions_requiring_live_verification():
    person, project = str(uuid4()), str(uuid4())

    class Backend(InMemoryServerServices):
        def get_principal(self, principal_id):
            return {
                "principal_id": principal_id,
                "provider": "gitlab",
                "issuer": "https://gitlab.example.test",
                "subject": "42",
                "display_name": "Исследователь",
                "system_roles": [],
                "active": True,
            }

    backend = Backend()
    backend._projects[project] = {"project_id": project, "name": "Проект", "state": "active"}
    backend._acl[(project, person)] = {"sewer"}
    client = TestClient(
        create_app(services=backend, session_resolver=lambda token: SessionPrincipal(person, "gitlab", "42"))
    )
    response = client.get("/api/v1/principals/me/identity", headers={"Authorization": "Bearer token"})
    assert response.status_code == 200
    row = response.json()["projects"][0]
    assert row["permissions"] == ["view_project", "view_history", "export_statistics"]
    assert set(row["conditional_permissions"]) == {"import_artifact", "run_plugin", "add_note"}
