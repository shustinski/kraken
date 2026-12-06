"""Project-shared work board views."""

from typing import Any

from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.session import SessionPrincipal
from kraken_server.services import ForbiddenError, ValidationError


def register(ctx: HttpContext) -> None:
    app, backend = ctx.app, ctx.backend
    Depends, Header = ctx.Depends, ctx.Header

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/work-views")
    def list_views(project_id: str, actor: SessionPrincipal = Depends(ctx.project_reader)) -> dict[str, Any]:
        return backend.list_shared_work_views(project_id, actor.principal_id)

    @app.put(f"{API_PREFIX}/projects/{{project_id}}/work-views/{{view_id}}")
    def save_view(
        project_id: str,
        view_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(ctx.shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        if not ctx.has_project_access(project_id, actor):
            raise ForbiddenError("Project membership is required")
        if set(payload) != {"name", "filters"}:
            raise ValidationError("Expected name and filters")
        return backend.save_shared_work_view(
            project_id,
            view_id,
            payload,
            ctx.command_context(actor, idempotency_key, if_match, revision_required=True),
        )

    @app.delete(f"{API_PREFIX}/projects/{{project_id}}/work-views/{{view_id}}")
    def delete_view(
        project_id: str,
        view_id: str,
        actor: SessionPrincipal = Depends(ctx.shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        if not ctx.has_project_access(project_id, actor):
            raise ForbiddenError("Project membership is required")
        return backend.delete_shared_work_view(
            project_id,
            view_id,
            ctx.command_context(actor, idempotency_key, if_match, revision_required=True),
        )
