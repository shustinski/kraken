"""Local account and project-role administration. These operations never go through HTTP."""

from __future__ import annotations

from kraken_manager.domain.common import ProjectId, validate_uuid
from kraken_manager.domain.identity import PrincipalProvider, ProjectRole, SystemRole


def account_by_username(store: object, username: str) -> object:
    account = store.get_by_username(username)  # type: ignore[attr-defined]
    if account is None:
        raise ValueError(f"Учётная запись «{username}» не найдена")
    return account


def create_account(store: object, username: str, display_name: str, password: str, *,
                   identities: object | None = None) -> str:
    if identities is not None:
        holder = identities.find_by_login(username.strip().casefold())  # type: ignore[attr-defined]
        if holder is not None and holder.provider is not PrincipalProvider.LOCAL:
            raise ValueError(f"Логин «{username}» уже занят доменной учётной записью")
    try:
        account = store.create_account(username, display_name, password, actor_id=None)  # type: ignore[attr-defined]
    except ValueError:
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "IntegrityError":
            raise ValueError(f"Логин «{username}» уже занят") from exc
        raise
    return str(account.account_id)


def set_account_enabled(store: object, username: str, *, enabled: bool) -> str:
    account = account_by_username(store, username)
    try:
        updated = store.set_enabled(  # type: ignore[attr-defined]
            account.account_id,
            enabled,
            actor_id=None,
            preserve_last_admin=not enabled,
        )
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    return str(updated.account_id)


def delete_account(store: object, username: str, *, services: object | None = None) -> str:
    account = account_by_username(store, username)
    account_id = str(account.account_id)
    if services is not None:
        _remove_principal(services, account_id)
    store.delete_account(account_id)  # type: ignore[attr-defined]
    return account_id


def _remove_principal(services: object, principal_id: str) -> None:
    engine = getattr(services, "engine", None)
    identities = getattr(services, "identities", None)
    if engine is None or identities is None or not hasattr(identities, "acl"):
        return
    import sqlalchemy as sa

    with engine.begin() as connection:
        connection.execute(sa.delete(identities.acl).where(sa.or_(
            identities.acl.c.principal_id == principal_id,
            identities.acl.c.granted_by == principal_id,
        )))
        connection.execute(
            sa.text("UPDATE performers SET principal_id = NULL WHERE principal_id = :id"),
            {"id": principal_id},
        )
        connection.execute(
            sa.text("DELETE FROM federated_sessions WHERE principal_id = :id"),
            {"id": principal_id},
        )
        connection.execute(sa.delete(identities.principals).where(
            identities.principals.c.principal_id == principal_id,
        ))


def set_server_admin(store: object, username: str, *, grant: bool) -> str:
    return _set_system_role(store, username, SystemRole.SERVER_ADMIN, grant=grant)


def set_department_manager(store: object, username: str, *, grant: bool) -> str:
    return _set_system_role(store, username, SystemRole.DEPARTMENT_MANAGER, grant=grant)


def _set_system_role(store: object, username: str, role: SystemRole, *, grant: bool) -> str:
    account = account_by_username(store, username)
    if grant:
        store.grant_global_role(account.account_id, role.value, actor_id=None)  # type: ignore[attr-defined]
    else:
        store.revoke_global_role(  # type: ignore[attr-defined]
            account.account_id,
            role.value,
            actor_id=None,
            preserve_last_enabled=role is SystemRole.SERVER_ADMIN,
        )
    return str(account.account_id)


def reset_password(store: object, username: str, password: str) -> str:
    account = account_by_username(store, username)
    if getattr(account, "auth_provider", "local") != "local":
        raise ValueError("Пароль управляется доменом — сброс пароля недоступен для доменных учётных записей")
    store.reset_password(account.account_id, password, actor_id=None)  # type: ignore[attr-defined]
    return str(account.account_id)


def revoke_sessions(store: object, username: str) -> str:
    account = account_by_username(store, username)
    store.revoke_all_sessions(account.account_id, actor_id=None)  # type: ignore[attr-defined]
    return str(account.account_id)


def revoke_maintainer(
    services: object,
    accounts: object,
    *,
    project: str,
    username: str,
) -> None:
    """Remove maintainer from any holder, including the last one in the project."""

    from kraken_admin.application.roles import all_principals, set_roles, snapshot

    target = account_by_username(accounts, username)
    project_id = _project_identifier(services, project)
    identity = next(item for item in all_principals(services, accounts) if str(item.id) == str(target.account_id))
    current = services.project_roles(project_id, str(target.account_id))  # type: ignore[attr-defined]
    desired = frozenset(ProjectRole(role) for role in current["roles"]) - {ProjectRole.MAINTAINER}
    set_roles(services, accounts, project_id=project_id, principal=identity, desired=desired,
              expected_revision=int(current["revision"]),
              expected_snapshot=snapshot(services.identities.assignments_for(ProjectId(project_id))))


def account_type_label(auth_provider: object) -> str:
    """Человекочитаемый тип учётной записи для таблиц."""
    return "доменная" if str(auth_provider) == "ldap" else "серверная"


def account_rows(store: object) -> list[dict[str, object]]:
    roles = store.global_roles_by_account()  # type: ignore[attr-defined]
    return [
        {
            "account_id": account.account_id,
            "username": account.username,
            "display_name": account.display_name,
            "enabled": bool(account.enabled),
            "auth_provider": getattr(account, "auth_provider", "local"),
            "system_roles": sorted(roles.get(str(account.account_id), ())),
            "created_at": str(account.created_at),
        }
        for account in store.list_accounts(include_disabled=True)  # type: ignore[attr-defined]
    ]


def audit_rows(store: object, *, limit: int = 500) -> list[dict[str, object]]:
    return [dict(item) for item in store.administration_audit(limit=limit)]  # type: ignore[attr-defined]


def display_name_for(
    identifier: object,
    *,
    accounts: object | None = None,
    services: object | None = None,
) -> str:
    """Return a person's display name. Raw account ids and hashes stay hidden."""

    text = str(identifier or "").strip()
    if not text:
        return ""
    from kraken_admin.application.roles import CONSOLE_ACTOR_ID

    if text == CONSOLE_ACTOR_ID:
        return "Kraken Admin"
    if accounts is not None:
        account = accounts.get_account(text) if hasattr(accounts, "get_account") else None  # type: ignore[attr-defined]
        if account is None and hasattr(accounts, "get_by_username"):
            account = accounts.get_by_username(text)  # type: ignore[attr-defined]
        if account is not None:
            return str(account.display_name or account.username)
    identities = getattr(services, "identities", None)
    if identities is not None and hasattr(identities, "get"):
        principal = identities.get(text)
        if principal is not None:
            return str(getattr(principal, "display_name", "") or getattr(principal, "subject", ""))
    compact = text.replace("-", "")
    if len(compact) >= 32 and all(character in "0123456789abcdefABCDEF" for character in compact):
        return ""
    return text


def project_rows(services: object) -> list[dict[str, object]]:
    return [
        {
            "project_id": str(item["project_id"]),
            "name": str(item["name"]),
            "state": str(item.get("state", "")),
        }
        for item in services.list_projects(include_archived=True)  # type: ignore[attr-defined]
    ]


def maintainer_rows(services: object, project_id: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    people = {
        str(person.id): person for person in services.identities.list_for_project(  # type: ignore[attr-defined]
            ProjectId(project_id), include_inactive=True
        )
    }
    for assignment in services.identities.assignments_for(ProjectId(project_id)):  # type: ignore[attr-defined]
        if not assignment.active:
            continue
        principal = people.get(str(assignment.principal_id))
        rows.append(
            {
                "principal_id": str(assignment.principal_id),
                "username": principal.subject if principal is not None else str(assignment.principal_id),
                "display_name": principal.display_name if principal is not None else "",
                "role": assignment.role.value,
            }
        )
    return rows


def _project_identifier(services: object, project: str) -> str:
    from kraken_server.services import NotFoundError as MissingProject
    from kraken_server.services import ValidationError

    try:
        validate_uuid(project, field="project_id")
    except ValueError:
        matches = [
            item
            for item in services.list_projects(include_archived=True)  # type: ignore[attr-defined]
            if str(item.get("name")) == project
        ]
        if len(matches) != 1:
            raise ValueError(f"Проект «{project}» не найден")
        return str(matches[0]["project_id"])
    try:
        found = services.get_project(project)  # type: ignore[attr-defined]
    except (MissingProject, ValidationError) as exc:
        raise ValueError(f"Проект «{project}» не найден") from exc
    return str(found["project_id"])
