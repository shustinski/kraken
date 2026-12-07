"""Read a personal profile without merging identities across storage backends."""

from __future__ import annotations

from urllib.parse import urlsplit
from typing import NotRequired, TypedDict

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.errors import AuthenticationRequiredError
from kraken_manager.domain.identity import Permission, Principal, PrincipalProvider, SystemRole
from kraken_manager.domain.roles import CATALOG, current_acting_role

_PERMISSIONS = {
    "view_project": "Просмотр проекта",
    "view_history": "Просмотр истории",
    "export_statistics": "Экспорт статистики",
    "rename_project": "Переименование проекта",
    "archive_project": "Архивирование проекта",
    "migrate_project": "Перенос проекта",
    "manage_acl": "Управление доступом",
    "manage_structure": "Управление структурой",
    "assign_work": "Назначение работ",
    "manage_review": "Управление проверками",
    "accept_review": "Приёмка результатов",
    "import_artifact": "Импорт данных",
    "run_plugin": "Запуск обработки",
    "add_note": "Добавление заметок",
    "return_review": "Возврат на доработку",
}
_SYSTEM_ROLES = {
    SystemRole.SERVER_ADMIN: "Администратор сервера",
    SystemRole.DEPARTMENT_MANAGER: "Руководитель отдела",
}
_PROVIDERS = {
    PrincipalProvider.LOCAL: "Учётная запись Kraken",
    PrincipalProvider.LDAP: "LDAP",
    PrincipalProvider.GITLAB: "GitLab",
}


class ProfileIdentity(TypedDict):
    accounts: list[dict]
    projects: list[dict]
    warnings: list[str]
    remote_principal_id: NotRequired[str]


def _account(person: Principal, location: str, department: str) -> dict:
    return {
        "name": person.display_name,
        "login": person.login or person.subject,
        "provider": _PROVIDERS[person.provider],
        "location": location,
        "department": department,
        "groups": [],
        "email": person.email or "",
        "status": person.status_text or "",
        "global_roles": [_SYSTEM_ROLES[role] for role in sorted(person.system_roles)],
    }


def _project(identifier, name, location, roles, permissions, *, source: str, principal_id: str) -> dict:
    return {
        "id": str(identifier),
        "source": source,
        "principal_id": str(principal_id),
        "name": name,
        "location": location,
        "roles": [CATALOG.roles[str(role)].title for role in sorted(roles)],
        "permissions": [title for permission, title in _PERMISSIONS.items() if permission in permissions],
    }


def load_identity(service, session) -> ProfileIdentity:
    """Resolve each current session, then fetch only that identity's own data."""
    from kraken_hub.infrastructure.remote.parts.extract_review_archive import RemoteServerError
    from kraken_hub.infrastructure.remote.parts.principal_server_payload import _principal_from_server_payload

    result: ProfileIdentity = {"accounts": [], "projects": [], "warnings": []}
    # A standalone remote backend has no local session to resolve.
    standalone_remote = callable(getattr(service, "current_principal", None))
    local = None if standalone_remote else getattr(service, "local", service)
    remote = service if standalone_remote else getattr(service, "remote", None)
    if local is not None:
        person = local.resolve_session(session.token)
        if person is None or not person.active or person.id != session.principal.id:
            raise AuthenticationRequiredError("Локальная сессия завершена. Войдите снова.")
        result["accounts"].append(_account(person, "На этом компьютере", ""))
        policy = AuthorizationPolicy()
        for project in local.list_projects():
            roles = local.project_roles(project.id, person.id)
            permissions = {
                permission.value
                for permission in Permission
                if policy.decide(principal=person, storage=local.profile, permission=permission, roles=roles).allowed
            }
            if Permission.VIEW_PROJECT.value in permissions:
                row = _project(
                    project.id,
                    project.name,
                    "На этом компьютере",
                    roles,
                    permissions,
                    source="local",
                    principal_id=person.id,
                )
                acting_role = current_acting_role()
                if acting_role is not None and acting_role in roles:
                    row["acting_role"] = CATALOG.roles[acting_role].title
                result["projects"].append(row)
    if remote is not None:
        try:
            payload = remote.personal_identity()
        except RemoteServerError, OSError:
            result["warnings"].append("Серверный профиль недоступен. Проверьте подключение и обновите страницу.")
        else:
            person = _principal_from_server_payload(payload["principal"])
            result["remote_principal_id"] = str(person.id)
            address = urlsplit(remote.base_url)
            host = address.hostname or ""
            if address.port:
                host += f":{address.port}"
            location = f"Сервер {host}"
            member = payload["department_member"]
            department = payload.get("directory_department") or ("Отдел сервера" if member else "")
            account = _account(person, location, department)
            account["groups"] = list(payload.get("groups", ()))
            account["status"] = payload["principal"].get("status_text") or ""
            result["accounts"].append(account)
            if member is None:
                result["warnings"].append("Сервер не предоставляет сведения о принадлежности к отделу.")
            for project in payload["projects"]:
                row = _project(
                    project["project_id"],
                    project["name"],
                    location,
                    project["roles"],
                    project["permissions"],
                    source="remote",
                    principal_id=person.id,
                )
                if project.get("acting_role"):
                    row["acting_role"] = CATALOG.roles[project["acting_role"]].title
                if project.get("conditional_permissions"):
                    row["conditional_permissions"] = [
                        title
                        for permission, title in _PERMISSIONS.items()
                        if permission in project["conditional_permissions"]
                    ]
                result["projects"].append(row)
    return result
