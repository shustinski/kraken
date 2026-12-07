"""Department management and employee task routes."""

from datetime import datetime
from uuid import UUID

from kraken_manager.domain.identity import SystemRole
from kraken_manager.domain.roles import current_acting_role
from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.session import SessionPrincipal
from kraken_server.services import ConflictError, ForbiddenError, ValidationError


def register(ctx: HttpContext) -> None:
    prefix = f"{API_PREFIX}/department"
    backend = ctx.backend
    Depends = ctx.Depends
    Header = ctx.Header

    def capability():
        if not hasattr(backend, "department_timeline"):
            raise ConflictError("Для управления отделом требуется постоянное хранилище сервера")

    def is_admin(subject):
        return SystemRole.SERVER_ADMIN in ctx.system_roles(subject) and current_acting_role() in {None, "admin"}

    def is_manager(subject):
        roles = ctx.system_roles(subject)
        acting = current_acting_role()
        return (SystemRole.SERVER_ADMIN in roles and acting in {None, "admin"}) or (
            SystemRole.DEPARTMENT_MANAGER in roles and acting is None
        )

    def require_management(subject: SessionPrincipal) -> SessionPrincipal:
        if not is_manager(subject):
            raise ForbiddenError("Управление отделом доступно руководителю или администратору")
        capability()
        return subject

    def reader(subject: SessionPrincipal = Depends(ctx.principal)) -> SessionPrincipal:
        return require_management(subject)

    def writer(subject: SessionPrincipal = Depends(ctx.shared_mutation_actor)) -> SessionPrincipal:
        return require_management(subject)

    @ctx.app.get(f"{prefix}/timeline")
    def timeline(start: datetime, end: datetime, subject: SessionPrincipal = Depends(reader)):
        report = backend.department_timeline(subject.principal_id, start, end)
        return report if is_admin(subject) else {**report, "candidates": []}

    @ctx.app.put(f"{prefix}/members/{{performer_id}}", status_code=204)
    def change_membership(performer_id: UUID, payload: dict, subject: SessionPrincipal = Depends(writer)):
        if not is_admin(subject):
            raise ForbiddenError("Изменять состав отдела может администратор сервера")
        if set(payload) != {"included"} or not isinstance(payload["included"], bool):
            raise ValidationError("Укажите, входит ли сотрудник в отдел")
        backend.department_set_member(subject.principal_id, str(performer_id), payload["included"])

    @ctx.app.post(f"{prefix}/tasks", status_code=201)
    def add_task(
        payload: dict,
        subject: SessionPrincipal = Depends(writer),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        if payload.get("project_id") is not None and not ctx.has_project_access(str(payload["project_id"]), subject):
            raise ForbiddenError("Нет доступа к выбранному проекту")
        return backend.department_add_task(
            payload, ctx.command_context(subject, idempotency_key, None, revision_required=False)
        )

    @ctx.app.get(f"{prefix}/my-tasks")
    def my_tasks(subject: SessionPrincipal = Depends(ctx.principal)):
        capability()
        return backend.department_my_tasks(subject.principal_id)

    @ctx.app.get(f"{prefix}/profile-activity")
    def profile_activity(subject: SessionPrincipal = Depends(ctx.principal)):
        capability()
        return backend.department_profile_activity(subject.principal_id, manager=is_manager(subject))

    @ctx.app.get(f"{prefix}/tasks/{{item_id}}")
    def get_task(item_id: UUID, subject: SessionPrincipal = Depends(ctx.principal)):
        capability()
        return backend.department_get_task(subject.principal_id, str(item_id), manager=is_manager(subject))

    @ctx.app.post(f"{prefix}/tasks/bulk-assign")
    def bulk_assign(
        payload: dict,
        subject: SessionPrincipal = Depends(writer),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        fields = {"item_ids", "performer_id", "revision"}
        if set(payload) not in (fields, fields | {"project_id", "plan_id"}):
            raise ValidationError("Укажите задачи, исполнителя и ревизию очереди")
        if "project_id" in payload:
            if not isinstance(payload["project_id"], str) or not isinstance(payload["plan_id"], str):
                raise ValidationError("Укажите проект и план выбранных задач")
            if not ctx.has_project_access(payload["project_id"], subject):
                raise ForbiddenError("Нет доступа к выбранному проекту")
        return backend.department_bulk_assign(
            payload, ctx.command_context(subject, idempotency_key, None, revision_required=False),
        )

    @ctx.app.get(f"{prefix}/automation/overdue")
    def preview_overdue(_subject: SessionPrincipal = Depends(reader)):
        return backend.department_preview_overdue()

    @ctx.app.post(f"{prefix}/automation/overdue")
    def escalate_overdue(
        payload: dict,
        subject: SessionPrincipal = Depends(writer),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        if set(payload) != {"revision", "as_of"} or not isinstance(payload["as_of"], str):
            raise ValidationError("Укажите ревизию и время предварительного просмотра")
        context = ctx.command_context(subject, idempotency_key, None, revision_required=False)
        return backend.department_escalate_overdue(payload["revision"], payload["as_of"], context)

    @ctx.app.put(f"{prefix}/automation/overdue/policy", status_code=204)
    def set_overdue_automatic(payload: dict, subject: SessionPrincipal = Depends(writer)):
        if not is_admin(subject):
            raise ForbiddenError("Менять автоматические правила может администратор сервера")
        if set(payload) != {"enabled"} or not isinstance(payload["enabled"], bool):
            raise ValidationError("Укажите, включено ли автоматическое повышение приоритета")
        backend.department_set_overdue_automatic(subject.principal_id, payload["enabled"])

    @ctx.app.put(f"{prefix}/members/{{performer_id}}/capacity", status_code=204)
    def capacity(performer_id: UUID, payload: dict, subject: SessionPrincipal = Depends(writer)):
        if set(payload) != {"hours"}:
            raise ValidationError("Укажите доступные часы в рабочий день")
        backend.department_set_capacity(subject.principal_id, str(performer_id), payload["hours"])

    @ctx.app.post(f"{prefix}/tasks/commands")
    def task_command(
        payload: dict,
        subject: SessionPrincipal = Depends(ctx.shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        capability()
        if payload.get("project_id") is not None and not ctx.has_project_access(str(payload["project_id"]), subject):
            raise ForbiddenError("Нет доступа к выбранному проекту")
        return backend.department_task_command(
            payload,
            ctx.command_context(subject, idempotency_key, None, revision_required=False),
            manager=is_manager(subject),
        )

    @ctx.app.get(f"{prefix}/projects/{{project_id}}/execution-choices")
    def execution_choices(project_id: UUID, subject: SessionPrincipal = Depends(reader)):
        if not ctx.has_project_access(str(project_id), subject):
            raise ForbiddenError("Нет доступа к выбранному проекту")
        return backend.department_execution_choices(str(project_id), subject.principal_id)
