"""Viewport, history, statistics and legacy analysis publication."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import anyio
from fastapi import Request
from fastapi.responses import Response, StreamingResponse
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.interface.http.tile_timing import TIMING
from kraken_core.frame_matrix import profiling
from kraken_core.frame_matrix.transport import DETAIL_MEDIA_TYPE, RASTER_STREAM_LIMIT, RASTER_MEDIA_TYPE, pack_details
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
    visible_reads = anyio.CapacityLimiter(6)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/viewport", response_model=dict[str, Any])
    def viewport(
        response: Response,
        project_id: str,
        layer_id: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        lod: int = 0,
        include_missing: bool = True,
        detail_tiles: bool = False,
        include_previews: bool = True,
        known_previews: str = Query(default="", max_length=48 * 65),
        known_prefixes: str = Query(default="", max_length=80 * 25),
        accept: str = Header(default=""),
        representation_id: list[str] = Query(default=[]),
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any] | Response:
        response.headers["Vary"] = "Accept"
        read_viewport = backend.matrix_viewport
        options = {}
        binary = accept == DETAIL_MEDIA_TYPE and getattr(backend, "supports_binary_details", False)
        if detail_tiles and lod == 0 and (x2 - x1 + 1) * (y2 - y1 + 1) <= (256 if binary else 128):
            read_viewport = getattr(backend, "matrix_detail_viewport", read_viewport)
            if known_previews and getattr(backend, "supports_known_previews", False):
                options["known_previews"] = known_previews
            if known_prefixes and getattr(backend, "supports_preview_prefixes", False):
                options["known_prefixes"] = known_prefixes
            if binary:
                options["binary_details"] = True
            if not include_previews and getattr(backend, "supports_separate_raster", False):
                options["include_previews"] = False
        payload = read_viewport(
            project_id,
            layer_id=layer_id,
            representation_ids=representation_id,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            lod=lod,
            include_missing=include_missing,
            **options,
        )
        if options.get("binary_details"):
            return Response(content=pack_details(payload), media_type=DETAIL_MEDIA_TYPE, headers={"Vary": "Accept"})
        return payload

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

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/matrix-raster-index", response_model=None)
    def raster_index(
        project_id: str, layer_id: str, representation_id: list[str] = Query(default=[]),
        _: SessionPrincipal = Depends(project_reader),
    ):
        read = getattr(backend, "matrix_raster_index", None)
        if read is None:
            raise NotFoundError("matrix raster pages unavailable")
        try:
            return read(project_id, layer_id, representation_id)
        except MatrixTileNotReady:
            return Response(status_code=202)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/matrix-raster-page")
    def raster_page(
        project_id: str,
        layer_id: str,
        column: int = Query(ge=0),
        row: int = Query(ge=0),
        packed_pixels: bool = False,
        representation_id: list[str] = Query(default=[]),
        _: SessionPrincipal = Depends(project_reader),
    ) -> Response:
        read = getattr(backend, "matrix_raster_page", None)
        if read is None:
            raise NotFoundError("matrix raster pages unavailable")
        try:
            page = read(project_id, layer_id, representation_id, column, row, packed_pixels=packed_pixels)
        except MatrixTileNotReady:
            return Response(status_code=202)
        return Response(page, media_type=RASTER_MEDIA_TYPE)

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/matrix-raster-pages")
    def raster_pages(
        project_id: str, layer_id: str, page: list[str] = Query(min_length=1, max_length=RASTER_STREAM_LIMIT),
        representation_id: list[str] = Query(default=[]), _: SessionPrincipal = Depends(project_reader),
        compact: bool = False,
    ) -> Response:
        read = getattr(backend, "matrix_raster_pages", None)
        if read is None:
            raise NotFoundError("Matrix raster batches unavailable")
        try:
            coordinates = tuple(tuple(map(int, value.split(","))) for value in page)
            if any(len(point) != 2 or min(point) < 0 or max(point) > 2**31 - 1 for point in coordinates):
                raise ValueError("Invalid raster page coordinates")
            if len(set(coordinates)) != len(coordinates):
                raise ValueError("Repeated raster page")
        except ValueError as exc:
            raise ValidationError("Invalid raster page coordinates") from exc
        options = {"compact": True} if compact else {}
        return StreamingResponse(read(project_id, layer_id, representation_id, coordinates, **options),
                                 media_type="application/octet-stream")

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/matrix-raster-window")
    async def raster_window(
        project_id: str, layer_id: str, page: list[str] = Query(min_length=1, max_length=32),
        representation_id: list[str] = Query(default=[]), authorization: str | None = Header(default=None),
        compact: bool = False,
        neighbors: bool = False,
    ) -> Response:
        from kraken_core.frame_matrix.transport import WINDOW_CELL_LIMIT

        masks = {}
        try:
            for value in page:
                x, y, bits = value.split(",")
                key = int(x), int(y)
                if min(key) < 0 or max(key) >= 2**31 or not 1 <= len(bits) <= 16 or key in masks:
                    raise ValueError
                mask = int(bits, 16)
                if mask <= 0:
                    raise ValueError
                masks[key] = mask
            if sum(mask.bit_count() for mask in masks.values()) > WINDOW_CELL_LIMIT:
                raise ValueError
        except ValueError as exc:
            raise ValidationError("Invalid raster window") from exc
        options = {"compact": True} if compact else {}
        if neighbors:
            options["neighbors"] = True
        def authorized_pixels():
            # Use the same session and membership checks as every project read.
            # Keep them and the file read in one worker so a camera jump does
            # not rejoin the background request queue between checks.
            project_reader(project_id, ctx.principal(authorization))
            read = getattr(backend, "matrix_raster_window", None)
            if read is None:
                raise NotFoundError("Matrix raster windows unavailable")
            try:
                return read(project_id, layer_id, representation_id, masks, **options)
            except MatrixTileNotReady as exc:
                raise ctx.HTTPException(503, detail="Raster view is being refreshed", headers={"Retry-After": "1"}) from exc

        return Response(await anyio.to_thread.run_sync(authorized_pixels, limiter=visible_reads), media_type=RASTER_MEDIA_TYPE)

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
        include_registered_count: bool = False,
        x1: int = 1,
        y1: int = 1,
        x2: int | None = None,
        y2: int | None = None,
        _: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        count = getattr(backend, "representation_frame_count", None)
        if count_only and callable(count) and as_of is None and not frame_id and (x1, y1, x2, y2) == (1, 1, None, None):
            result = {"count": count(project_id, layer_id, representation_id)}
            if include_registered_count:
                registered = getattr(backend, "registered_layer_frame_count", None)
                if registered is not None:
                    result["registered_count"] = registered(project_id, layer_id)
            return result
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

    @app.get(f"{API_PREFIX}/projects/{{project_id}}/history/recent-own")
    def recent_own_history(
        project_id: str,
        actor: SessionPrincipal = Depends(project_reader),
    ) -> dict[str, Any]:
        return backend.recent_own_history(project_id, actor.principal_id)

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
