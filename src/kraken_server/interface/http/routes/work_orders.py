"""Issued work orders."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from uuid import UUID

from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.session import SessionPrincipal
from kraken_server.services import ForbiddenError, NotFoundError, ValidationError
from kraken_manager.domain.work_reference import WorkReference


def register(ctx: HttpContext) -> None:
    app = ctx.app
    backend = ctx.backend
    heavy_operations = ctx.heavy_operations
    Depends = ctx.Depends
    Header = ctx.Header
    Query = ctx.Query
    run_in_threadpool = ctx.run_in_threadpool
    StreamingResponse = ctx.StreamingResponse
    shared_mutation_actor = ctx.shared_mutation_actor
    project_reader = ctx.project_reader
    command_context = ctx.command_context

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/work-orders")
    def list_work_orders(
        project_id: str,
        assignee_id: list[str] | None = Query(default=None),
        created_by_id: list[str] | None = Query(default=None),
        file_job_id: list[str] | None = Query(default=None, max_length=80),
        order_id: str | None = None,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        if file_job_id is not None:
            if order_id is not None or assignee_id is not None or created_by_id is not None:
                raise ValidationError("File job lookup cannot be combined with work-order filters")
            return {"job_ids": backend.file_work_job_ids(project_id, file_job_id)}
        if order_id is not None:
            order = backend.get_work_order(project_id, order_id)
            if order is None or (
                (assignee_id or created_by_id)
                and order["assignee_id"] not in (assignee_id or ())
                and order["created_by"] not in (created_by_id or ())
            ):
                return {"items": []}
            return {"items": [order]}
        return {
            "items": backend.list_work_orders(
                project_id, assignee_ids=None if not assignee_id else tuple(assignee_id),
                created_by_ids=None if not created_by_id else tuple(created_by_id),
            )
        }

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/work-orders/{{order_id}}/package")
    async def download_work_order_package(
        project_id: str,
        order_id: str,
        actor: SessionPrincipal = Depends(project_reader),
    ) -> Any:
        order = backend.get_work_order(project_id, order_id)
        if order is None or order.get("placement") != "server" or order.get("kind") != "vector_review":
            raise NotFoundError("Server review package was not found")
        assignee = backend.get_performer(str(order["assignee_id"]))
        if assignee is None or str(assignee.get("principal_id")) != actor.principal_id:
            raise ForbiddenError("Only the assigned reviewer may download this package")
        directory_for = getattr(backend, "_server_work_directory", None)
        if not callable(directory_for):
            raise ValidationError("Server review package storage is unavailable")
        package = Path(directory_for(project_id, str(order.get("related_batch_id"))))
        if (package.is_symlink() or package.is_junction() or not package.is_dir()
                or package.resolve() != Path(order["destination"]).resolve()):
            raise NotFoundError("Server review package is unavailable")

        def build_archive() -> tuple[Path, Path]:
            staging = Path(tempfile.mkdtemp(prefix="kraken-issued-review-"))
            archive = staging / "review.zip"
            try:
                total = 0
                count = 0
                with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as output:
                    for source in package.rglob("*"):
                        if source.is_symlink() or source.is_junction():
                            raise ValidationError("Review package contains a symbolic link")
                        if not source.is_file():
                            continue
                        count += 1
                        total += source.stat().st_size
                        if count > 250_000 or total > 16 * 1024**3:
                            raise ValidationError("Review package exceeds the size limit")
                        output.write(source, source.relative_to(package).as_posix())
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            return staging, archive

        async with heavy_operations:
            staging, archive = await run_in_threadpool(build_archive)

        def chunks() -> Any:
            try:
                with archive.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        yield chunk
            finally:
                shutil.rmtree(staging, ignore_errors=True)

        return StreamingResponse(
            chunks(), media_type="application/zip",
            headers={"Content-Length": str(archive.stat().st_size)},
        )

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/work-orders", status_code=201)
    def issue_work_order(
        project_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return backend.issue_work_order(
            project_id,
            payload,
            command_context(actor, idempotency_key, None, revision_required=False),
        )

    planned = f"{API_PREFIX}/projects/{{project_id}}/planned-work/{{plan_id}}/{{item_id}}"

    @app.post(planned + "/preflight")
    def preflight_planned_issue(
        project_id: UUID, plan_id: UUID, item_id: UUID, payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return backend.preflight_planned_issue(
            WorkReference(str(project_id), str(plan_id), str(item_id)), payload,
            command_context(actor, idempotency_key, None, revision_required=False),
        )

    @app.post(planned + "/issue", status_code=201)
    def issue_planned_order(
        project_id: UUID, plan_id: UUID, item_id: UUID, payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return backend.issue_work_order(
            str(project_id), payload, command_context(actor, idempotency_key, None, revision_required=False),
            work_reference=WorkReference(str(project_id), str(plan_id), str(item_id)),
        )

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/work-orders/legacy-migration")
    async def plan_legacy_work_order_migration(
        project_id: str, actor: SessionPrincipal = Depends(shared_mutation_actor),
    ) -> dict[str, Any]:
        method = getattr(backend, "plan_legacy_work_order_migration", None)
        if not callable(method):
            raise ValidationError("Legacy migration requires a persistent metadata backend")
        async with heavy_operations:
            return await run_in_threadpool(method, project_id, actor.principal_id)

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/work-orders/legacy-migration")
    async def migrate_legacy_work_orders(
        project_id: str, payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        method = getattr(backend, "migrate_legacy_work_orders", None)
        if not callable(method):
            raise ValidationError("Legacy migration requires a persistent metadata backend")
        context = command_context(actor, idempotency_key, None, revision_required=False)
        async with heavy_operations:
            return await run_in_threadpool(method, project_id, payload, context)

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/work-orders/{{order_id}}/cancel")
    def cancel_work_order(
        project_id: str,
        order_id: str,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        return backend.cancel_work_order(
            project_id,
            order_id,
            command_context(actor, idempotency_key, if_match, revision_required=False),
        )

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/work-orders/{{order_id}}/progress")
    def report_work_progress(
        project_id: str,
        order_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        return backend.report_work_progress(
            project_id, order_id, payload,
            command_context(actor, idempotency_key, if_match, revision_required=True),
        )

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/work-orders/{{order_id}}/complete")
    def complete_work_order(
        project_id: str,
        order_id: str,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        return backend.complete_work_order(
            project_id,
            order_id,
            command_context(actor, idempotency_key, if_match, revision_required=False),
        )
