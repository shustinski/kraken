"""Self-only profile against migrated PostgreSQL and the real HTTP routes."""

from fastapi.testclient import TestClient

from kraken_manager.domain.identity import Performer, Principal, ProjectRole, ProjectRoleAssignment
from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.composition import HybridSessionResolver
from tests.test_admin_project_workflows import project

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_self_profile_postgres_roles_department_directory_and_isolation(database):
    services, accounts, owner, _ = database
    services.accounts = accounts
    services.performer_store = PostgresPerformerStore(services.engine)
    visible = project(services, owner, "Открытый пользователю")
    hidden = project(services, owner, "Недоступный пользователю")
    person = Principal.ldap(
        subject="lab-reader", display_name="Лаборант", issuer="ldap://directory", login="lab-reader"
    )
    services.identities.save(person, directory_affiliations=("Лаборатория", ("Исследователи", "Контроль")))
    performer = services.performer_store.create(
        Performer.create(name="Лаборант", color="#123456", principal_id=person.id)
    )
    services.identities.assign(
        ProjectRoleAssignment.create(
            project_id=visible["project_id"],
            principal_id=person.id,
            role=ProjectRole.VIEWER,
            assigned_by=owner.id,
        )
    )
    services.department_set_member(owner.id, performer.id, True)
    resolver = HybridSessionResolver(accounts, services.identities, None, performers=services.performer_store)
    owner_session = accounts.authenticate("admin", "password")

    def session(token):
        if token == "directory-token":
            return SessionPrincipal(person.id, "ldap", "lab-reader")
        return resolver(token)

    client = TestClient(
        create_app(services=services, account_store=accounts, session_resolver=session, project_access_mode="acl")
    )
    response = client.get("/api/v1/principals/me/identity", headers={"Authorization": "Bearer directory-token"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["principal"]["login"] == "lab-reader"
    assert payload["department_member"] is True
    assert payload["directory_department"] == "Лаборатория"
    assert payload["groups"] == ["Исследователи", "Контроль"]
    assert payload["projects"] == [
        {
            "project_id": visible["project_id"],
            "name": "Открытый пользователю",
            "roles": ["viewer"],
            "permissions": ["view_project", "view_history", "export_statistics"],
        }
    ]
    assert hidden["project_id"] not in str(payload)
    admin = client.get("/api/v1/principals/me/identity", headers={"Authorization": f"Bearer {owner_session.token}"})
    assert admin.status_code == 200, admin.text
    assert admin.json()["principal"]["system_roles"] == ["server_admin"]
    assert all("manage_acl" in row["permissions"] for row in admin.json()["projects"])
    services.department_set_member(owner.id, performer.id, False)
    services.identities.revoke(visible["project_id"], person.id, ProjectRole.VIEWER)
    refreshed = client.get("/api/v1/principals/me/identity", headers={"Authorization": "Bearer directory-token"})
    assert refreshed.json()["projects"] == []
    assert refreshed.json()["department_member"] is False
