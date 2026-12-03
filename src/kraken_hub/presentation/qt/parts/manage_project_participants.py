"""manager_app: manage project participants."""

from __future__ import annotations

from uuid import uuid4

from kraken_hub.application.remote_error import RemoteServerError
from kraken_manager.domain.identity import ProjectRole
from kraken_manager.presentation.qt.models import ProjectListItem


class ManageProjectParticipantsMixin:
    def manage_project_participants(self, item: ProjectListItem | None) -> None:
        if item is None:
            return
        try:
            self._open_project_participants(item)
        except RemoteServerError as exc:
            self._error(f"Не удалось открыть участников и роли проекта «{item.name}».\n{exc}")

    def _open_project_participants(self, item: ProjectListItem) -> None:
        from kraken_manager.domain.roles import bind_acting_role
        from kraken_manager.presentation.qt.role_management import RoleManagementDialog

        project = self.service.get_project(item.project_id)
        if project is None:
            self._error("Проект больше не доступен.")
            return
        creator_id, assignments = self.service.project_role_assignments(project.id)
        project_principals = getattr(self.service, "list_role_candidates", None)
        directory = (
            project_principals(project.id, include_inactive=True)
            if callable(project_principals)
            else self.service.list_principals(include_inactive=True)
        )
        participant_ids = {creator_id}
        for recipient, _role, grantor in assignments:
            participant_ids.update((recipient, grantor))
        principals = [person for person in directory if person.active or str(person.id) in participant_ids]
        actor = self.session.principal
        resolve_actor = getattr(self.service, "project_session_principal", None)
        if resolve_actor is not None:
            actor = resolve_actor(project.id, actor)

        def change(principal, role: ProjectRole, enabled: bool) -> None:
            revision = self.service.project_role_revision(project.id, principal.id)
            if enabled:
                self.service.assign_project_role(
                    principal=actor,
                    project=project,
                    target_principal_id=principal.id,
                    role=role,
                    expected_revision=revision,
                    idempotency_key=str(uuid4()),
                )
            else:
                self.service.revoke_project_role(
                    principal=actor,
                    project=project,
                    target_principal_id=principal.id,
                    role=role,
                    expected_revision=revision,
                    idempotency_key=str(uuid4()),
                )

        actor_roles = [role for recipient, role, _grantor in assignments if recipient == str(actor.id)]
        rank = {role.value: index for index, role in enumerate(ProjectRole)}
        actor_roles.sort(key=lambda role: rank.get(role.value, 100))

        def remember(role: ProjectRole | None) -> None:
            bind_acting_role(self.service, role.value if role else None)

        if actor_roles:
            remember(actor_roles[0])
        RoleManagementDialog(
            self.shell,
            project_name=project.name,
            principals=principals,
            creator_id=creator_id,
            actor_id=str(actor.id),
            initial_assignments=assignments,
            load_assignments=lambda: self.service.project_role_assignments(project.id)[1],
            change_role=change,
            acting_roles=actor_roles,
            on_acting_role=remember,
        ).exec()
