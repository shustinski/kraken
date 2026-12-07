"""PostgreSQL Principal and Kraken-owned project ACL adapters."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from kraken_manager.domain.common import PrincipalId, ProjectId
from kraken_manager.domain.identity import (
    Principal,
    PrincipalProvider,
    ProjectRole,
    ProjectRoleAssignment,
    SystemRole,
    parse_project_role,
)

from .event_store import _sqlalchemy, enqueue_directory_notice


def _identity_tables() -> tuple[Any, Any, Any]:
    sa, _ = _sqlalchemy()
    metadata = sa.MetaData()
    principals = sa.Table(
        "principals",
        metadata,
        sa.Column("principal_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("external_key", sa.Text, nullable=False, unique=True),
        sa.Column("provider", sa.Text, nullable=False),
        sa.Column("issuer", sa.Text),
        sa.Column("subject", sa.Text, nullable=False),
        sa.Column("display_name", sa.Text, nullable=False),
        sa.Column("email", sa.Text),
        sa.Column("enabled", sa.Boolean, nullable=False),
        sa.Column("system_roles", sa.JSON, nullable=False),
        sa.Column("login", sa.Text),
        sa.Column("login_key", sa.Text),
        sa.Column("avatar_url", sa.Text),
        sa.Column("avatar_source", sa.Text),
        sa.Column("status_text", sa.Text),
        sa.Column("profile_updated_at", sa.DateTime(timezone=True)),
        sa.Column("directory_affiliations", sa.JSON),
    )
    sa.Index(
        "ux_principals_login_key",
        principals.c.login_key,
        unique=True,
        postgresql_where=sa.text("login_key IS NOT NULL"),
    )
    acl = sa.Table(
        "project_acl",
        metadata,
        sa.Column("project_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("principal_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("role", sa.Text, primary_key=True),
        sa.Column("granted_by", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("granted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
    )
    return metadata, principals, acl


@functools.cache
def _shared_identity_tables() -> Any:
    """Table objects are immutable; build them once per process, not per unit of work."""
    return _identity_tables()


class PostgresIdentityAclStore:
    def __init__(self, engine: Any, *, connection: Any | None = None, create_schema_for_tests: bool = False) -> None:
        self.engine = engine
        self.connection = connection
        self.metadata, self.principals, self.acl = _shared_identity_tables()
        if create_schema_for_tests:
            self.metadata.create_all(engine)

    @contextmanager
    def _scope(self, *, write: bool = False) -> Iterator[Any]:
        if self.connection is not None:
            yield self.connection
            return
        context = self.engine.begin() if write else self.engine.connect()
        with context as connection:
            yield connection

    @staticmethod
    def _principal(row: Any) -> Principal:
        return Principal(
            id=PrincipalId(str(row["principal_id"])),
            provider=PrincipalProvider(str(row["provider"])),
            subject=str(row["subject"]),
            issuer=row["issuer"],
            display_name=str(row["display_name"]),
            email=row["email"],
            active=bool(row["enabled"]),
            system_roles=frozenset(SystemRole(value) for value in row["system_roles"]),
            login=row.get("login"),
            avatar_url=row.get("avatar_url"),
            avatar_source=row.get("avatar_source"),
            status_text=row.get("status_text"),
        )

    def _select_principals(self):
        """Read only the Principal fields. Directory memberships have their own self-only query."""
        sa, _ = _sqlalchemy()
        p = self.principals.c
        return sa.select(p.principal_id, p.provider, p.subject, p.issuer, p.display_name,
                         p.email, p.enabled, p.system_roles, p.login, p.avatar_url, p.avatar_source, p.status_text)

    def get(self, principal_id: PrincipalId) -> Principal | None:
        with self._scope() as connection:
            row = connection.execute(
                self._select_principals().where(self.principals.c.principal_id == str(principal_id))
            ).mappings().first()
        return None if row is None else self._principal(row)

    def principal_names(self, identifiers) -> dict[str, str]:
        sa, _ = _sqlalchemy()
        table = self.principals
        with self._scope() as connection:
            rows = connection.execute(sa.select(table.c.principal_id, table.c.display_name).where(
                table.c.principal_id.in_(tuple(identifiers))
            ))
            return {str(identifier): name for identifier, name in rows}

    def get_by_external_key(self, external_key: str) -> Principal | None:
        with self._scope() as connection:
            row = connection.execute(
                self._select_principals().where(self.principals.c.external_key == external_key)
            ).mappings().first()
        return None if row is None else self._principal(row)

    def find_by_login(self, login_key: str) -> Principal | None:
        with self._scope() as connection:
            row = connection.execute(
                self._select_principals().where(self.principals.c.login_key == login_key)
            ).mappings().first()
        return None if row is None else self._principal(row)

    def list(self, *, include_inactive: bool = False) -> tuple[Principal, ...]:
        statement = self._select_principals()
        if not include_inactive:
            statement = statement.where(self.principals.c.enabled.is_(True))
        statement = statement.order_by(
            self.principals.c.display_name,
            self.principals.c.principal_id,
        )
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple(self._principal(row) for row in rows)

    def list_for_project(
        self, project_id: ProjectId, *, include_inactive: bool = False
    ) -> tuple[Principal, ...]:
        sa, _ = _sqlalchemy()
        statement = self._select_principals().where(
            self.principals.c.principal_id.in_(
                sa.select(self.acl.c.principal_id).where(
                    self.acl.c.project_id == str(project_id),
                    self.acl.c.revoked_at.is_(None),
                )
            )
        )
        if not include_inactive:
            statement = statement.where(self.principals.c.enabled.is_(True))
        statement = statement.order_by(self.principals.c.display_name, self.principals.c.principal_id)
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple(self._principal(row) for row in rows)

    def directory_affiliations(self, principal_id: PrincipalId) -> tuple[str | None, tuple[str, ...]]:
        sa, _ = _sqlalchemy()
        with self._scope() as connection:
            value = connection.scalar(sa.select(self.principals.c.directory_affiliations).where(
                self.principals.c.principal_id == str(principal_id), self.principals.c.provider == "ldap",
            ))
        return (value["department"], tuple(value["groups"])) if value else (None, ())

    def save(self, principal: Principal, *, directory_affiliations: tuple[str | None, tuple[str, ...]] | None = None) -> None:
        sa, pg_insert = _sqlalchemy()
        values = {
            "principal_id": str(principal.id),
            "external_key": principal.external_key,
            "provider": principal.provider.value,
            "issuer": principal.issuer,
            "subject": principal.subject,
            "display_name": principal.display_name,
            "email": principal.email,
            "enabled": principal.active,
            "system_roles": sorted(role.value for role in principal.system_roles),
            "login": principal.login,
            "login_key": principal.login_key,
            "avatar_url": principal.avatar_url,
            "avatar_source": principal.avatar_source,
            "status_text": principal.status_text,
            "profile_updated_at": sa.func.now(),
        }
        # On conflict only the identity/claim columns are refreshed: login and
        # login_key travel with the in-memory principal (saving with
        # login=None clears the stored claim), while the avatar/status profile
        # columns are never touched, so a manual avatar or status survives
        # every subsequent save.
        p = self.principals.c
        updated_fields = (
            "external_key", "provider", "issuer", "subject", "display_name", "email",
            "enabled", "system_roles", "login", "login_key",
        )
        changed_fields = [
            getattr(p, name).is_distinct_from(values[name]) for name in updated_fields if name != "system_roles"
        ]
        changed_fields.append(sa.cast(p.system_roles, sa.Text).is_distinct_from(json.dumps(values["system_roles"])))
        if directory_affiliations is not None:
            department, groups = directory_affiliations
            values["directory_affiliations"] = {"department": department, "groups": list(groups)}
            updated_fields += ("directory_affiliations",)
            changed_fields.append(sa.cast(p.directory_affiliations, sa.Text).is_distinct_from(
                json.dumps(values["directory_affiliations"])))
        with self._scope(write=True) as connection:
            changed = connection.execute(
                pg_insert(self.principals)
                .values(**values)
                .on_conflict_do_update(
                    index_elements=[p.principal_id],
                    set_={getattr(p, name): values[name] for name in updated_fields},
                    where=sa.or_(*changed_fields),
                )
                .returning(p.principal_id)
            ).scalar_one_or_none()
            if changed is not None:
                enqueue_directory_notice(connection, "principal", str(principal.id))

    def sync_avatar(self, principal_id: PrincipalId, avatar_url: str | None) -> None:
        sa, _ = _sqlalchemy()
        with self._scope(write=True) as connection:
            changed = connection.execute(
                sa.update(self.principals)
                .where(
                    self.principals.c.principal_id == str(principal_id),
                    sa.func.coalesce(self.principals.c.avatar_source, "") != "manual",
                    self.principals.c.avatar_url.is_distinct_from(avatar_url),
                )
                .values(avatar_url=avatar_url, avatar_source="ldap", profile_updated_at=sa.func.now())
            )
            if changed.rowcount:
                enqueue_directory_notice(connection, "principal", str(principal_id))

    def set_manual_avatar(self, principal_id: PrincipalId, avatar_url: str) -> None:
        sa, _ = _sqlalchemy()
        with self._scope(write=True) as connection:
            changed = connection.execute(
                sa.update(self.principals)
                .where(self.principals.c.principal_id == str(principal_id),
                       sa.or_(self.principals.c.avatar_url.is_distinct_from(avatar_url),
                              self.principals.c.avatar_source.is_distinct_from("manual")))
                .values(avatar_url=avatar_url, avatar_source="manual", profile_updated_at=sa.func.now())
            )
            if changed.rowcount:
                enqueue_directory_notice(connection, "principal", str(principal_id))

    def set_status(self, principal_id: PrincipalId, status_text: str) -> None:
        sa, _ = _sqlalchemy()
        with self._scope(write=True) as connection:
            changed = connection.execute(
                sa.update(self.principals)
                .where(self.principals.c.principal_id == str(principal_id),
                       self.principals.c.status_text.is_distinct_from(status_text))
                .values(status_text=status_text, profile_updated_at=sa.func.now())
            )
            if changed.rowcount:
                enqueue_directory_notice(connection, "principal", str(principal_id))

    def roles_for(self, project_id: ProjectId, principal_id: PrincipalId) -> frozenset[ProjectRole]:
        sa, _ = _sqlalchemy()
        with self._scope() as connection:
            roles = connection.execute(
                sa.select(self.acl.c.role).where(
                    self.acl.c.project_id == str(project_id),
                    self.acl.c.principal_id == str(principal_id),
                    self.acl.c.revoked_at.is_(None),
                )
            ).scalars().all()
        return frozenset(parse_project_role(role) for role in roles)

    def project_ids_for(self, principal_id: PrincipalId) -> frozenset[str]:
        sa, _ = _sqlalchemy()
        with self._scope() as connection:
            project_ids = connection.execute(
                sa.select(self.acl.c.project_id)
                .where(
                    self.acl.c.principal_id == str(principal_id),
                    self.acl.c.revoked_at.is_(None),
                )
                .distinct()
            ).scalars().all()
        return frozenset(str(project_id) for project_id in project_ids)

    def roles_by_project_for(self, principal_id: PrincipalId) -> dict[str, frozenset[ProjectRole]]:
        """Read the current user's active project grants in one query."""
        sa, _ = _sqlalchemy()
        with self._scope() as connection:
            rows = connection.execute(sa.select(self.acl.c.project_id, self.acl.c.role).where(
                self.acl.c.principal_id == str(principal_id), self.acl.c.revoked_at.is_(None),
            )).all()
        roles: dict[str, set[ProjectRole]] = {}
        for project_id, role in rows:
            roles.setdefault(str(project_id), set()).add(parse_project_role(role))
        return {project_id: frozenset(values) for project_id, values in roles.items()}

    def assignments_for(self, project_id: ProjectId) -> tuple[ProjectRoleAssignment, ...]:
        sa, _ = _sqlalchemy()
        with self._scope() as connection:
            rows = connection.execute(
                sa.select(self.acl).where(
                    self.acl.c.project_id == str(project_id),
                    self.acl.c.revoked_at.is_(None),
                )
            ).mappings().all()
        return tuple(
            ProjectRoleAssignment(
                project_id=project_id,
                principal_id=PrincipalId(str(row["principal_id"])),
                role=parse_project_role(row["role"]),
                assigned_by=PrincipalId(str(row["granted_by"])),
                assigned_at=row["granted_at"],
                revoked_at=None,
            )
            for row in rows
        )

    def assign(self, assignment: ProjectRoleAssignment) -> None:
        _, pg_insert = _sqlalchemy()
        values = {
            "project_id": str(assignment.project_id),
            "principal_id": str(assignment.principal_id),
            "role": assignment.role.value,
            "granted_by": str(assignment.assigned_by),
            "granted_at": assignment.assigned_at,
            "revoked_at": assignment.revoked_at,
        }
        with self._scope(write=True) as connection:
            connection.execute(
                pg_insert(self.acl)
                .values(**values)
                .on_conflict_do_update(
                    index_elements=[self.acl.c.project_id, self.acl.c.principal_id, self.acl.c.role],
                    set_={
                        "granted_by": values["granted_by"],
                        "granted_at": values["granted_at"],
                        "revoked_at": values["revoked_at"],
                    },
                )
            )

    def revoke(self, project_id: ProjectId, principal_id: PrincipalId, role: ProjectRole) -> None:
        sa, _ = _sqlalchemy()
        with self._scope(write=True) as connection:
            connection.execute(
                sa.update(self.acl)
                .where(
                    self.acl.c.project_id == str(project_id),
                    self.acl.c.principal_id == str(principal_id),
                    self.acl.c.role == role.value,
                    self.acl.c.revoked_at.is_(None),
                )
                .values(revoked_at=datetime.now(UTC))
            )


__all__ = ["PostgresIdentityAclStore"]

