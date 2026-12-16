"""Representations on a layer."""

from __future__ import annotations

from typing import Any
from datetime import datetime
from uuid import uuid4
from kraken_manager.domain.project import RepresentationKind, RepresentationPurpose

from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.session import SessionPrincipal
from kraken_server.services import ValidationError


def register(ctx: HttpContext) -> None:
    app = ctx.app
    backend = ctx.backend
    heavy_operations = ctx.heavy_operations
    Depends = ctx.Depends
    HTTPException = ctx.HTTPException
    Header = ctx.Header
    run_in_threadpool = ctx.run_in_threadpool
    shared_mutation_actor = ctx.shared_mutation_actor
    project_reader = ctx.project_reader
    command_context = ctx.command_context

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/import-plan")
    async def plan_import_directory(
        project_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
    ) -> dict[str, Any]:
        if not isinstance(payload.get("directory"), str) or not payload["directory"].strip():
            raise ValidationError("A source directory is required")
        operation = getattr(backend, "plan_import_directory", None)
        if operation is None:
            raise HTTPException(status_code=503, detail="Server import planning is unavailable")
        async with heavy_operations:
            return await run_in_threadpool(
                operation, project_id, payload,
                command_context(actor, str(uuid4()), None, revision_required=False),
            )

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/layers/{{layer_id}}/representations/{{representation_id}}/import")
    async def commit_managed_import(
        project_id: str,
        layer_id: str,
        representation_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        context = command_context(actor, idempotency_key, None, revision_required=False)
        if not isinstance(payload.get("plan"), dict):
            raise ValidationError("An import plan is required")
        operation = getattr(backend, "commit_managed_import", None)
        if operation is None:
            raise HTTPException(status_code=503, detail="Server representation import is unavailable")
        async with heavy_operations:
            return await run_in_threadpool(operation, project_id, layer_id, representation_id, payload, context)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/representations/{{representation_id}}")
    def get_project_representation(
        project_id: str,
        representation_id: str,
        include_archived: bool = False,
        as_of: datetime | None = None,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        return backend.get_representation(
            project_id, representation_id, include_archived=include_archived, as_of=as_of
        )

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/layers/{{layer_id}}/representations/{{representation_id}}")
    def get_representation(
        project_id: str,
        layer_id: str,
        representation_id: str,
        include_archived: bool = False,
        as_of: datetime | None = None,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        return backend.get_representation(project_id, representation_id, layer_id=layer_id, include_archived=include_archived, as_of=as_of)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/layers/{{layer_id}}/representations")
    def list_representations(
        project_id: str,
        layer_id: str,
        include_archived: bool = False,
        as_of: datetime | None = None,
        kind: RepresentationKind | None = None,
        source_image_representation_id: str | None = None,
        purpose: RepresentationPurpose | None = None,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        options = {} if as_of is None else {"as_of": as_of}
        for key, value in (("kind", kind), ("source_image_representation_id", source_image_representation_id),
                           ("purpose", purpose)):
            if value is not None:
                options[key] = value
        return {"items": backend.list_representations(
            project_id, layer_id, include_archived=include_archived, **options
        )}

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/layers/{{layer_id}}/representations",
        status_code=201,
    )
    def create_representation(
        project_id: str,
        layer_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        return backend.create_representation(
            project_id,
            layer_id,
            payload,
            command_context(actor, idempotency_key, if_match, revision_required=True),
        )

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/layers/{{layer_id}}/representations/{{representation_id}}/prepare-inputs"
    )
    async def prepare_representation_inputs(
        project_id: str,
        layer_id: str,
        representation_id: str,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        operation = getattr(backend, "materialize_representation_inputs", None)
        if operation is None:
            raise HTTPException(status_code=503, detail="Сервер не поддерживает подготовку изображений")
        context = command_context(actor, idempotency_key, None, revision_required=False)

        def prepare_inputs():
            from kraken_core.frame_matrix import profiling

            return profiling.profile_call(
                "image_preparation",
                lambda: operation(project_id, layer_id, representation_id, context),
                label="server",
            )

        async with heavy_operations:
            return await run_in_threadpool(prepare_inputs)

    @app.patch(f"{API_PREFIX}/projects/{{project_id}}/layers/{{layer_id}}/representations/{{representation_id}}")
    def update_representation(
        project_id: str,
        layer_id: str,
        representation_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        return backend.update_representation(
            project_id,
            layer_id,
            representation_id,
            payload,
            command_context(actor, idempotency_key, if_match, revision_required=True),
        )

    @app.post(
        f"{API_PREFIX}/projects/{{project_id}}/layers/{{layer_id}}/representations/{{representation_id}}/apply-stitching-layout"
    )
    async def apply_stitching_layout(
        project_id: str,
        layer_id: str,
        representation_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        if not isinstance(payload.get("stitching_version_id"), str) or not payload["stitching_version_id"].strip():
            raise ValidationError("A stitching file version is required")
        if not isinstance(payload.get("dry_run", False), bool):
            raise ValidationError("dry_run must be a boolean")
        operation = getattr(backend, "apply_stitching_layout", None)
        if operation is None:
            raise HTTPException(status_code=503, detail="Применение раскладки BDT недоступно на сервере")
        context = command_context(actor, idempotency_key, if_match, revision_required=False)
        async with heavy_operations:
            return await run_in_threadpool(operation, project_id, layer_id, representation_id, payload, context)
