"""composition: revoke project role."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from kraken_manager.application.dto import (
    AssignProjectRoleCommand,
    CommandContext,
    RevokeProjectRoleCommand,
)
from kraken_manager.domain.common import (
    PerformerId,
    PrincipalId,
    ProjectId,
)
from kraken_manager.domain.identity import (
    Permission,
    Performer,
    Principal,
    ProjectRole,
    ROLE_PERMISSIONS,
)
from kraken_manager.domain.project import (
    Project,
)
from kraken_manager.infrastructure.auth.identity_store import LocalIdentityAclStore
from kraken_manager.infrastructure.auth.local import LocalAccountStore, ScryptPasswordHasher
from kraken_manager.infrastructure.auth.performer_store import LocalSQLitePerformerStore
from kraken_manager.infrastructure.filesystem import (
    FilesystemEventStore,
    LocalProjectUnitOfWorkFactory,
    filesystem_storage_profile,
)
from kraken_manager.infrastructure.workspace_files import WorkspaceFileService, WorkspaceRegistry
from kraken_hub.infrastructure.credentials.secret_store import KeyringSecretStore

from kraken_hub.composition.parts.frame_cell_snapshot import (
    DesktopSession,
    DesktopStorageProfiles,
    SystemClock,
    default_data_dir,
)


class RevokeProjectRoleMixin:
    def execute_project_command(self, command):
        from kraken_manager.application.project_commands import user_project_command_definition

        user_project_command_definition(type(command))
        return self._commands(command.project_id).execute(command)

    @property
    def local_administration(self):
        return self

    @property
    def supports_server_connection(self) -> bool:
        return False

    @property
    def server_connection(self):
        return None

    def _commands(self, project_id):
        return self._compose_commands(self._uow(str(project_id)))

    def _compose_commands(self, uow_factory):
        from kraken_manager.application.project_commands import ProjectCommandService
        from kraken_manager.infrastructure.workspace_rename import FilesystemWorkspaceRenameStorage
        from kraken_manager.infrastructure.layer_deletion import WorkspaceLayerDeletionStorage

        return ProjectCommandService(
            uow_factory, self.profiles, self.clock,
            rename_storage=FilesystemWorkspaceRenameStorage(
                self.workspace_files, invalidate=self._external_source_indexes.clear,
            ),
            deletion_storage=WorkspaceLayerDeletionStorage(self.workspace_files),
        )

    def __init__(
        self,
        data_dir: Path | str | None = None,
        *,
        secret_store: object | None = None,
    ) -> None:
        self.data_dir = Path(data_dir or default_data_dir()).resolve()
        self.catalog_root = self.data_dir / "catalog"
        self.catalog_root.mkdir(parents=True, exist_ok=True)
        self.accounts = LocalAccountStore(self.data_dir / "accounts.sqlite3", ScryptPasswordHasher())
        self.identities = LocalIdentityAclStore(self.data_dir / "identity.sqlite3")
        self.performers = LocalSQLitePerformerStore(self.data_dir / "identity.sqlite3")
        self.profile = filesystem_storage_profile(str(self.catalog_root))
        self.workspace_registry = WorkspaceRegistry(self.catalog_root)
        self.workspace_files = WorkspaceFileService(self.workspace_registry)
        self.default_source_root = self.data_dir / "workspace-source"
        self.default_derived_root = self.data_dir / "workspace-derived"
        self.default_source_root.mkdir(parents=True, exist_ok=True)
        self.default_derived_root.mkdir(parents=True, exist_ok=True)
        self._external_source_indexes: dict[
            tuple[str, str, int], tuple[Path | None, ...]
        ] = {}
        self.profiles = DesktopStorageProfiles(self.profile)
        self.clock = SystemClock()
        self.secrets = secret_store or KeyringSecretStore()

        from kraken_manager.application.backend_contract import validate_project_operations
        validate_project_operations(self)

        def no_project_selected():
            raise RuntimeError("Command assembly must not open project storage")

        # Validate the exact same dependency composition without creating a
        # dummy project, a database transaction, or a filesystem event stream.
        self._compose_commands(no_project_selected)

    @property
    def has_accounts(self) -> bool:
        return self.accounts.account_count() > 0

    def create_initial_account(self, username: str, display_name: str, password: str) -> DesktopSession:
        """Create and sign in the first workstation-local account."""
        if self.has_accounts:
            raise ValueError("A local account already exists")
        account = self.accounts.create_account(username, display_name, password)
        principal = Principal.local(
            subject=account.username,
            display_name=account.display_name,
            principal_id=account.account_id,
        )
        self.identities.save(principal)
        session = self.accounts.authenticate(account.username, password)
        if session is None:  # pragma: no cover - the freshly created account is enabled
            raise RuntimeError("The new local account could not be signed in")
        return DesktopSession(session.token, principal, session.expires_at)

    def list_performers(
        self, *, include_archived: bool = False,
        principal_ids: tuple[str, ...] | None = None, performer_ids: tuple[str, ...] | None = None,
    ) -> tuple[Performer, ...]:
        return self.performers.list(
            include_archived=include_archived, principal_ids=principal_ids, performer_ids=performer_ids
        )

    def get_performer(self, performer_id: PerformerId | str) -> Performer | None:
        return self.performers.get(PerformerId(str(performer_id)))

    def create_manual_performer(self, *, name: str, color: str) -> Performer:
        return self.performers.create(Performer.create(name=name, color=color))

    def update_performer(
        self,
        *,
        performer_id: PerformerId | str,
        name: str,
        color: str,
    ) -> Performer:
        performer = self.performers.get(PerformerId(str(performer_id)))
        if performer is None:
            raise ValueError(f"Performer {performer_id} was not found")
        return self.performers.update(replace(performer, name=name, color=color))

    def archive_performer(self, performer_id: PerformerId | str) -> Performer:
        return self.performers.archive(PerformerId(str(performer_id)))

    def project_roles(
        self, project_id: ProjectId | str, principal_id: PrincipalId | str
    ) -> frozenset[ProjectRole]:
        return self.identities.roles_for(ProjectId(str(project_id)), PrincipalId(str(principal_id)))

    def project_roles_by_principal(self, project_id: ProjectId | str) -> dict[str, frozenset[ProjectRole]]:
        roles: dict[str, set[ProjectRole]] = {}
        for assignment in self.identities.assignments_for(ProjectId(str(project_id))):
            roles.setdefault(str(assignment.principal_id), set()).add(assignment.role)
        return {identifier: frozenset(values) for identifier, values in roles.items()}

    def project_role_assignments(
        self, project_id: ProjectId | str,
    ) -> tuple[str | None, tuple[tuple[str, ProjectRole, str | None], ...]]:
        events = FilesystemEventStore(self.catalog_root, str(project_id))
        created = events.load_stream(f"project:{project_id}", event_types=("ProjectCreated",), through_revision=1)
        creator = str(created[0].actor.principal_id) if created else None
        return creator, tuple(
            (str(row.principal_id), row.role, str(row.assigned_by))
            for row in self.identities.assignments_for(ProjectId(str(project_id)))
        )

    def principal_names(self, project_id, identifiers) -> dict[str, str]:
        return self.identities.principal_names(identifiers)

    def list_principals(self, *, include_inactive: bool = False) -> tuple[Principal, ...]:
        return self.identities.list(include_inactive=include_inactive)

    def list_project_principals(
        self,
        project_id: ProjectId | str,
        *,
        include_inactive: bool = False,
    ) -> tuple[Principal, ...]:
        return self.identities.list_for_project(
            ProjectId(str(project_id)), include_inactive=include_inactive
        )

    def project_role_revision(
        self,
        project_id: ProjectId | str,
        principal_id: PrincipalId | str,
    ) -> int:
        return FilesystemEventStore(
            self.catalog_root,
            str(project_id),
        ).current_revision(f"acl:{project_id}:{principal_id}")

    def project_permissions(
        self,
        project_id: ProjectId | str,
        principal: Principal,
    ) -> frozenset[Permission]:
        permissions: set[Permission] = set()
        for role in self.project_roles(project_id, principal.id):
            permissions.update(ROLE_PERMISSIONS[role])
        return frozenset(permissions)

    def assign_project_role(
        self,
        *,
        principal: Principal,
        project: Project,
        target_principal_id: PrincipalId,
        role: ProjectRole,
        expected_revision: int,
        idempotency_key: str,
    ) -> frozenset[ProjectRole]:
        return self._commands(str(project.id)).execute(
            AssignProjectRoleCommand(
                context=CommandContext(actor=principal, idempotency_key=idempotency_key),
                project_id=project.id,
                principal_id=target_principal_id,
                role=role,
                expected_revision=expected_revision,
            )
        )

    def revoke_project_role(
        self,
        *,
        principal: Principal,
        project: Project,
        target_principal_id: PrincipalId,
        role: ProjectRole,
        expected_revision: int,
        idempotency_key: str,
    ) -> frozenset[ProjectRole]:
        if role is ProjectRole.MAINTAINER:
            owners = tuple(
                candidate
                for candidate in self.identities.list()
                if ProjectRole.MAINTAINER
                in self.identities.roles_for(project.id, candidate.id)
            )
            if len(owners) <= 1 and any(
                candidate.id == target_principal_id for candidate in owners
            ):
                raise ValueError("Нельзя отозвать роль последнего сопровождающего проекта.")
        return self._commands(str(project.id)).execute(
            RevokeProjectRoleCommand(
                context=CommandContext(actor=principal, idempotency_key=idempotency_key),
                project_id=project.id,
                principal_id=target_principal_id,
                role=role,
                expected_revision=expected_revision,
            )
        )

    def login(self, username: str, password: str) -> DesktopSession | None:
        session = self.accounts.authenticate(username, password)
        if session is None:
            return None
        principal = self.identities.get_by_external_key(f"local:{session.account.username}")
        if principal is None:
            principal = Principal.local(
                subject=session.account.username,
                display_name=session.account.display_name,
                principal_id=session.account.account_id,
            )
            self.identities.save(principal)
        return DesktopSession(session.token, principal, session.expires_at)

    def login_or_create_local(self, username: str, password: str) -> DesktopSession | None:
        """Sign in the local account for ``username``, mirroring a sign-in already
        verified remotely by creating the account when it is absent.

        Returns None when a local account with that username already exists and
        rejects the password — an existing local password is never overwritten —
        or when the name is not a valid local account name.
        """
        try:
            if self.accounts.get_by_username(username) is None:
                self.accounts.create_account(username, username, password)
        except ValueError:
            return None
        return self.login(username, password)

    def resolve_session(self, token: str) -> Principal | None:
        account = self.accounts.resolve_session(token)
        if account is None:
            return None
        return self.identities.get(PrincipalId(account.account_id))

    def _uow(self, project_id: str) -> LocalProjectUnitOfWorkFactory:
        return LocalProjectUnitOfWorkFactory(
            self.catalog_root,
            project_id,
            identities=self.identities,
            acl=self.identities,
        )
