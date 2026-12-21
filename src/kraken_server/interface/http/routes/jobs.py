"""Plugin job submission and agent lease heartbeat."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import Request

from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.session import SessionPrincipal
from kraken_server.operation_log import note_agent_profile, note_registration_denial
from kraken_server.services import ConflictError, NotFoundError


def register(ctx: HttpContext) -> None:
    app = ctx.app
    backend = ctx.backend
    agent_gateway = ctx.agent_gateway
    Depends = ctx.Depends
    HTTPException = ctx.HTTPException
    Header = ctx.Header
    shared_mutation_actor = ctx.shared_mutation_actor
    project_reader = ctx.project_reader
    command_context = ctx.command_context
    agent_identity = ctx.agent_identity
    desktop_identity = ctx.desktop_identity

    def lease_job(payload: dict[str, Any], agent: Any, job_id: str | None = None) -> dict[str, Any]:
        note_agent_profile(payload.get("hostname"), payload.get("plugin_id"))
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        requested = frozenset(str(item) for item in payload.get("capabilities", ()))
        if requested and not requested.issubset(agent.capabilities):
            if "host_id" not in payload or "plugin_id" not in payload:
                raise HTTPException(status_code=403, detail="Requested capability is not granted to this agent")
            requested &= agent.capabilities
            if not requested:
                raise HTTPException(status_code=403, detail="Machine token grants no requested operation")
        effective = agent if not requested else type(agent)(agent.token_id, agent.name, requested)
        options = {key: payload[key] for key in ("host_id", "plugin_id") if key in payload}
        if job_id is not None:
            options["job_id"] = job_id
        try:
            lease = agent_gateway.lease(effective, seconds=int(payload.get("lease_seconds", 60)), **options)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"job": lease}

    @app.post(f"{API_PREFIX}/agent/presence")
    def record_compute_presence(payload: dict[str, Any], agent: Any = Depends(agent_identity)) -> dict[str, Any]:
        note_agent_profile(payload.get("hostname"), payload.get("plugin_id"))
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        try:
            capabilities = agent_gateway.record_presence(agent, payload)
        except PermissionError as exc:
            note_registration_denial(str(exc))
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"registered": True, "capabilities": capabilities}

    @app.get(f"{API_PREFIX}/compute/hosts")
    def list_compute_hosts(_: SessionPrincipal = Depends(ctx.principal)) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        return {"hosts": agent_gateway.compute_hosts()}

    @app.post(f"{API_PREFIX}/agent/lease")
    def lease_agent_job(payload: dict[str, Any], agent: Any = Depends(agent_identity)) -> dict[str, Any]:
        return lease_job(payload, agent)

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/lease")
    def lease_targeted_agent_job(
        job_id: str, payload: dict[str, Any], agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        try:
            target = str(UUID(job_id))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="job_id must be a UUID") from exc
        return lease_job(payload, agent, target)

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/jobs/{{job_id}}/desktop-lease")
    def lease_desktop_job(
        project_id: str,
        job_id: str,
        request: Request,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
    ) -> dict[str, Any]:
        identity, actual_project_id = desktop_identity(request, actor, job_id)
        if actual_project_id != project_id:
            raise NotFoundError("Job was not found in the project")
        projections = getattr(backend, "projections", None)
        if projections is not None:
            from kraken_manager.domain.common import PluginJobId

            current = projections.get_plugin_job(PluginJobId(job_id))
            if current is not None and current.state.value == "partial":
                # The saved frames stay on disk. Re-open Contour for the rest
                # instead of importing the incomplete result on this click.
                lease = agent_gateway.resume_partial(identity, job_id=job_id, seconds=60)
                if lease is None:
                    raise ConflictError("The interactive job is already running")
                return {"job": lease}
        lease = agent_gateway.lease(identity, job_id=job_id, seconds=60)
        if lease is None:
            raise ConflictError("The interactive job is already running or has finished")
        backend.start_desktop_job(
            project_id, job_id, command_context(actor, f"desktop-start:{job_id}", None, revision_required=False)
        )
        return {"job": lease}

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/jobs")
    def list_project_jobs(
        project_id: str,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        items = backend.list_plugin_jobs(project_id)
        if agent_gateway is not None:
            from kraken_core.job_recovery import progress_fraction

            snapshots = agent_gateway.project_execution_states(project_id)
            for item in items:
                snapshot = snapshots.get(str(item["id"]), {})
                item["progress"] = max(float(item.get("progress", 0)),
                                       progress_fraction(snapshot.get("progress")))
        return {"items": items}

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/jobs/{{job_id}}")
    def get_project_job(
        project_id: str,
        job_id: str,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        item = backend.get_plugin_job(project_id, job_id)
        if agent_gateway is not None:
            from kraken_core.job_recovery import progress_fraction

            snapshot = agent_gateway.job_execution_state(project_id, str(item["id"]))
            item["progress"] = max(
                float(item.get("progress", 0)),
                progress_fraction(snapshot.get("progress")),
            )
        return item

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/execution-state")
    def save_agent_execution_state(
        job_id: str, payload: dict[str, Any], agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        try:
            agent_gateway.save_execution_state(job_id, agent, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"saved": True}

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/jobs", status_code=202)
    def submit_project_job(
        project_id: str,
        payload: dict[str, Any],
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return backend.submit_plugin_job(
            project_id,
            payload,
            command_context(actor, idempotency_key, None, revision_required=False),
        )

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/jobs/{{job_id}}/cancel")
    def cancel_project_job(
        project_id: str,
        job_id: str,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        return backend.cancel_plugin_job(
            project_id,
            job_id,
            command_context(actor, idempotency_key, if_match, revision_required=True),
        )

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/jobs/{{job_id}}/retry")
    def retry_project_job(
        project_id: str,
        job_id: str,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        context = command_context(actor, idempotency_key, if_match, revision_required=True)
        operation = getattr(backend, "retry_plugin_job", None)
        if operation is None:
            raise HTTPException(status_code=503, detail="Server job retry is unavailable")
        return operation(project_id, job_id, context)

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/jobs/{{job_id}}/confirm-partial")
    def confirm_partial_project_job(
        project_id: str,
        job_id: str,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        operation = getattr(backend, "confirm_partial_plugin_job", None)
        if operation is None:
            raise HTTPException(status_code=503, detail="Server partial confirmation is unavailable")
        return operation(
            project_id, job_id,
            command_context(actor, idempotency_key, None, revision_required=False),
        )

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/heartbeat")
    def heartbeat_agent_job(
        job_id: str,
        payload: dict[str, Any],
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        return {"lease_until": agent_gateway.heartbeat(
            job_id, agent, seconds=int(payload.get("lease_seconds", 60)), telemetry=payload.get("telemetry"),
        )}
