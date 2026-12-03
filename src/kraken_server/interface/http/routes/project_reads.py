"""Viewport, history, statistics and legacy analysis publication."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import Request
from fastapi.responses import Response
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.http.tile_timing import TIMING
from kraken_core.frame_matrix import profiling
from time import perf_counter
from kraken_server.interface.session import SessionPrincipal
from kraken_server.services import NotFoundError, ValidationError
from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady


def register(ctx: HttpContext) -> None:
    app = ctx.app
    backend = ctx.backend
    Depends = ctx.Depends
    Header = ctx.Header
    Query = ctx.Query
    run_in_threadpool = ctx.run_in_threadpool
    shared_mutation_actor = ctx.shared_mutation_actor
    project_reader = ctx.project_reader
    command_context = ctx.command_context

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/viewport")
    def viewport(
        project_id: str,
        layer_id: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        lod: int = 0,
        include_missing: bool = True,
        representation_id: list[str] = Query(default=[]),
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        return backend.matrix_viewport(
            project_id,
            layer_id=layer_id,
            representation_ids=representation_id,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            lod=lod,
            include_missing=include_missing,
        )

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/viewport-mosaic")
    def viewport_mosaic(
        project_id: str,
        layer_id: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        orientation: str = "y_down",
        pending: str = "",
        representation_id: list[str] = Query(default=[]),
        _: SessionPrincipal = Depends(project_reader),
    ) -> Response:
        started = perf_counter()
        outcome = "error"
        size = 0
        try:
            payload = backend.matrix_mosaic(
                project_id,
                layer_id=layer_id,
                representation_ids=representation_id,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                orientation=orientation,
            )
            outcome, size = "ready", len(payload)
        except MatrixTileNotReady:
            outcome = "not_ready"
            if pending == "accepted":
                return Response(status_code=202)
            raise NotFoundError("matrix tile is not prepared") from None
        finally:
            profiling.timing(
                TIMING, "tile_read", side="server", rect=f"{x1}:{y1}:{x2}:{y2}", orientation=orientation,
                result=outcome, bytes=size, ms=(perf_counter() - started) * 1000,
            )
        return Response(content=payload, media_type="image/png")

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/thumbnails/regenerate", status_code=202)
    def regenerate_thumbnails(
        project_id: str,
        layer_id: str | None = None,
        _: SessionPrincipal = Depends(shared_mutation_actor),
    ) -> dict[str, int]:
        return {"layers": backend.regenerate_matrix_tiles(project_id, layer_id=layer_id)}

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/frames")
    def frame_states(
        project_id: str,
        layer_id: str,
        representation_id: str,
        as_of: datetime | None = None,
        frame_id: str | None = None,
        count_only: bool = False,
        x1: int = 1,
        y1: int = 1,
        x2: int | None = None,
        y2: int | None = None,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        count = getattr(backend, "representation_frame_count", None)
        if count_only and callable(count) and as_of is None and not frame_id and (x1, y1, x2, y2) == (1, 1, None, None):
            return {"count": count(project_id, layer_id, representation_id)}
        project = backend.get_project(project_id)
        bounds = (x1, y1, int(project["width"]) if x2 is None else x2,
                  int(project["height"]) if y2 is None else y2)
        query = getattr(backend, "frame_cells", None)
        if callable(query):
            items = query(project_id, layer_id, representation_id, as_of=as_of, bounds=bounds, frame_id=frame_id)
            if count_only:
                return {"count": len({item["frame_id"] for item in items})}
            return {"items": items, "revision": max((item["modified_at"] for item in items), default=str(project["revision"]))}
        if as_of is not None:
            raise ValidationError("This backend does not support temporal frame queries")
        viewport = backend.matrix_viewport(
            project_id,
            layer_id=layer_id,
            representation_ids=(representation_id,),
            x1=bounds[0],
            y1=bounds[1],
            x2=bounds[2],
            y2=bounds[3],
            lod=0,
            include_missing=False,
        )
        items = viewport["cells"]
        if frame_id is not None:
            items = [item for item in items if str(item.get("frame_id")) == frame_id]
        if count_only:
            return {"count": len({item["frame_id"] for item in items if not item.get("missing")})}
        return {"items": items, "revision": viewport["revision"]}

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/history")
    def history(
        project_id: str,
        cursor: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        event_type: list[str] | None = Query(default=None),
        scope_id: str | None = None,
        as_of: datetime | None = None,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        if as_of is not None and as_of.utcoffset() is None:
            raise ValidationError("History timestamp requires a time zone")
        return backend.history(
            project_id,
            cursor=cursor,
            limit=limit,
            event_types=None if not event_type else tuple(event_type),
            scope_id=scope_id,
            as_of=as_of,
        )

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/stream-revision")
    def stream_revision(
        project_id: str,
        stream_id: str,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        return {"revision": backend.stream_revision(project_id, stream_id)}

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/events/{{event_id}}")
    def project_event(
        project_id: str,
        event_id: str,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        return backend.project_event(project_id, event_id)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/statistics")
    def statistics(
        project_id: str,
        start: datetime,
        end: datetime,
        timezone: str = "UTC",
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        if start.tzinfo is None or end.tzinfo is None:
            raise ValidationError("Statistics timestamps must include a timezone")
        try:
            report_timezone = ZoneInfo(timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValidationError(f"Unknown statistics timezone: {timezone}") from exc
        return backend.statistics(project_id, start=start, end=end, timezone=report_timezone)

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/analyses/karakal", status_code=201)
    async def publish_karakal_analysis(
        project_id: str,
        request: Request,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        payload = dict(await request.json())
        payload.setdefault("run_id", str(uuid4()))
        return await run_in_threadpool(
            backend.publish_karakal_analysis,
            project_id,
            payload,
            command_context(actor, idempotency_key, if_match, revision_required=True),
        )

    @app.post(f"{API_PREFIX}/projects/{{project_id}}/pipeline-actions", status_code=201)
    async def append_pipeline_event(
        project_id: str,
        request: Request,
        actor: SessionPrincipal = Depends(shared_mutation_actor),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> dict[str, Any]:
        payload = dict(await request.json())
        return await run_in_threadpool(
            backend.append_pipeline_event,
            project_id,
            payload,
            command_context(actor, idempotency_key, if_match, revision_required=True),
        )
