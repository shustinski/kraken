"""Current authenticated session and the principal's own profile."""

from __future__ import annotations

from typing import Any

from kraken_manager.domain.common import PrincipalId, validate_uuid
from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.session import SessionPrincipal
from kraken_server.services import ValidationError

MAX_STATUS_TEXT_LENGTH = 255
MAX_AVATAR_URL_LENGTH = 2048


def register(ctx: HttpContext) -> None:
    app = ctx.app
    backend = ctx.backend
    Depends = ctx.Depends
    principal = ctx.principal
    system_roles = ctx.system_roles
    HTTPException = ctx.HTTPException
    identities = ctx.identities

    @app.get(f"{API_PREFIX}/session")
    def current_session(subject: SessionPrincipal = Depends(principal)) -> dict[str, Any]:
        actor = backend.get_principal(subject.principal_id)
        if actor is None:
            return {
                "principal_id": subject.principal_id,
                "provider": (subject.provider if subject.provider in {"local", "gitlab", "ldap"} else "local"),
                "subject": subject.principal_id,
                "issuer": None,
                "display_name": subject.principal_id,
                "email": None,
                "active": True,
                "system_roles": sorted(system_roles(subject)),
            }
        payload = dict(actor)
        payload["system_roles"] = sorted(system_roles(subject))
        return payload

    @app.get(f"{API_PREFIX}/principals/me/identity")
    def own_identity(subject: SessionPrincipal = Depends(principal)) -> dict[str, Any]:
        from kraken_manager.application.authorization import AuthorizationPolicy
        from kraken_manager.domain.identity import Permission, Principal, PrincipalProvider, SystemRole, parse_project_role
        from kraken_manager.domain.roles import current_acting_role

        actor = current_session(subject)
        person = Principal(
            id=subject.principal_id, provider=PrincipalProvider(actor["provider"]),
            subject=actor["subject"], display_name=actor["display_name"], issuer=actor.get("issuer"),
            active=actor.get("active", True), system_roles=frozenset(SystemRole(role) for role in actor["system_roles"]),
        )
        if not person.active:
            raise HTTPException(status_code=403, detail="Account is inactive")
        policy = AuthorizationPolicy(ctx.access_mode)
        # The route composes the backend; it must not import the persistence layer. The server's
        # storage profile catalog is owned by the backend, so the profile comes from there.
        storage = backend.profiles.profile
        projects = (
            backend.list_projects() if ctx.access_mode == "trusted_network"
            else backend.list_projects_for_principal(subject.principal_id)
        )
        role_lookup = getattr(backend, "profile_project_roles", None)
        role_map = role_lookup(subject.principal_id) if role_lookup is not None else None
        items = []
        acting_role = current_acting_role()
        for project in projects:
            identifier = project["project_id"]
            roles = (
                role_map.get(identifier, ()) if role_map is not None
                else backend.project_roles(identifier, subject.principal_id)["roles"]
            )
            roles = frozenset(parse_project_role(role) for role in roles)
            permissions = [
                permission.value for permission in Permission
                if policy.decide(principal=person, storage=storage, permission=permission, roles=roles).allowed
            ]
            item = {"project_id": identifier, "name": project["name"],
                    "roles": sorted(role.value for role in roles), "permissions": permissions}
            if person.provider is PrincipalProvider.GITLAB:
                conditional = [
                    permission.value for permission in Permission if permission.value not in permissions
                    and policy.decide(principal=person, storage=storage, permission=permission,
                                      roles=roles, gitlab_identity_verified=True).allowed
                ]
                if conditional:
                    item["conditional_permissions"] = conditional
            if acting_role in roles or (acting_role == "admin" and SystemRole.SERVER_ADMIN in person.system_roles):
                item["acting_role"] = acting_role
            items.append(item)
        membership = getattr(backend, "principal_department", None)
        affiliations = getattr(getattr(backend, "identities", None), "directory_affiliations", None)
        department, groups = (None, ())
        if person.provider is PrincipalProvider.LDAP and affiliations is not None:
            department, groups = affiliations(person.id)
        return {
            "principal": actor, "projects": items,
            "department_member": membership(subject.principal_id) if membership else None,
            "directory_department": department, "groups": list(groups),
        }

    @app.patch(f"{API_PREFIX}/principals/me/profile")
    def update_own_profile(payload: dict[str, Any], subject: SessionPrincipal = Depends(principal)) -> dict[str, Any]:
        """Update the caller's own status text and manual avatar.

        Self-only by construction: the target is always the session's own
        principal id. The identity store is the only writer; AD is never
        consulted on an authenticated path.
        """
        if identities is None:
            raise HTTPException(status_code=503, detail="Identity catalog is not configured")
        status_text = payload.get("status_text")
        if status_text is not None and (
            not isinstance(status_text, str) or len(status_text) > MAX_STATUS_TEXT_LENGTH
        ):
            raise ValidationError(
                f"status_text must be a string of at most {MAX_STATUS_TEXT_LENGTH} characters"
            )
        avatar_url = payload.get("avatar_url")
        if avatar_url is not None and (
            not isinstance(avatar_url, str) or not avatar_url or len(avatar_url) > MAX_AVATAR_URL_LENGTH
        ):
            raise ValidationError(
                f"avatar_url must be a non-empty string of at most {MAX_AVATAR_URL_LENGTH} characters"
            )
        try:
            principal_id = PrincipalId(validate_uuid(subject.principal_id, field="principal_id"))
        except (TypeError, ValueError):
            principal_id = None
        if principal_id is None or identities.get(principal_id) is None:
            # The session resolves but its identity row does not exist: a data
            # anomaly, reported cleanly instead of failing with a 500.
            raise HTTPException(status_code=404, detail="Profile principal row is missing")
        if status_text is not None:
            identities.set_status(principal_id, status_text)
        if avatar_url is not None:
            identities.set_manual_avatar(principal_id, avatar_url)
        updated = identities.get(principal_id)
        if updated is None:
            raise HTTPException(status_code=404, detail="Profile principal row is missing")
        return {
            "login": updated.login,
            "display_name": updated.display_name,
            "avatar_url": updated.avatar_url,
            "status_text": updated.status_text,
        }
