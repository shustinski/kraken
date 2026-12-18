"""Durable deletion requests and project operation barriers."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from dataclasses import dataclass, field
from uuid import uuid4
from functools import wraps

import sqlalchemy as sa

from .services import ConflictError, ValidationError

REASON_LIMIT = 500
_StorageKey = tuple[str | None, int | None, str | None]
_STORAGE_GUARDS: ContextVar[frozenset[_StorageKey]] = ContextVar("kraken_storage_guards", default=frozenset())
# Time spent waiting before the inner HTTP journal middleware starts.
BARRIER_MS_KEY = "kraken_barrier_ms"


def _storage_key(engine) -> _StorageKey:
    url = engine.url
    return (url.host, url.port, url.database)


_GATE_ENGINES: dict = {}
_GATE_ENGINES_LOCK = threading.Lock()


def _gate_engine(url):
    """Pool kept apart from the application pool for storage/project barriers.

    Barriers live for whole (streamed) requests, so they must not starve the
    pool used by the operation they protect. A fresh connection per request,
    however, costs 30-130 ms on Windows; reuse them instead. Overflow is
    unbounded so barriers never wait for each other.
    """
    with _GATE_ENGINES_LOCK:
        engine = _GATE_ENGINES.get(url)
        if engine is None:
            engine = sa.create_engine(url, pool_size=5, max_overflow=-1, pool_pre_ping=True)
            _GATE_ENGINES[url] = engine
        return engine


def guarded_storage(function):
    """Fence direct filesystem commands as well as HTTP-mediated commands."""

    @wraps(function)
    def guarded(service, *args, **kwargs):
        engine = getattr(service, "engine", None)
        if getattr(getattr(engine, "dialect", None), "name", None) != "postgresql":
            return function(service, *args, **kwargs)
        key = _storage_key(engine)
        if key in _STORAGE_GUARDS.get():
            return function(service, *args, **kwargs)
        with _gate_engine(engine.url).begin() as connection:
            if not lock(connection, "kraken:storage", shared=True, attempt=True):
                raise ConflictError("Хранилище занято резервным копированием или очисткой. Повторите операцию.")
            token = _STORAGE_GUARDS.set(_STORAGE_GUARDS.get() | {key})
            try:
                return function(service, *args, **kwargs)
            finally:
                _STORAGE_GUARDS.reset(token)

    return guarded


def normalize_deletion_reason(value: object) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValidationError("Причина удаления должна быть текстом")
    reason = " ".join(value.split())
    if len(reason) > REASON_LIMIT:
        raise ValidationError(f"Причина удаления длиннее {REASON_LIMIT} символов")
    return reason


def request_table(metadata: sa.MetaData | None = None) -> sa.Table:
    return sa.Table(
        "project_deletion_requests",
        metadata if metadata is not None else sa.MetaData(),
        sa.Column("request_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("project_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("project_name", sa.Text, nullable=False),
        sa.Column("requested_by", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("state", sa.Text, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("plan", sa.JSON, nullable=False),
        sa.Column("completed", sa.JSON, nullable=False),
        sa.Column("error", sa.Text, nullable=False),
        sa.Column("reason", sa.Text, nullable=False, server_default=""),
    )


def lock(connection, key: str, *, shared: bool = False, attempt: bool = False) -> bool:
    if connection.dialect.name != "postgresql":
        return True
    function = "pg_" + ("try_" if attempt else "") + "advisory_xact_lock" + ("_shared" if shared else "")
    result = connection.execute(sa.text(f"SELECT {function}(hashtextextended(:key, 0))"), {"key": key}).scalar()
    return bool(result) if attempt else True


def wait_for_lock(
    connection,
    key: str,
    *,
    shared: bool = False,
    timeout: float = 30.0,
    interval: float = 0.2,
    sleep=time.sleep,
    clock=time.monotonic,
) -> bool:
    """Retry a non-blocking advisory lock so short API requests do not fail cleanup.

    Every project API request holds ``kraken:storage`` shared for its duration, so a
    single exclusive attempt fails whenever a Hub happens to be talking to the server.
    Polling (instead of a blocking wait) keeps new requests from queueing behind us.
    """
    deadline = clock() + timeout
    while True:
        if lock(connection, key, shared=shared, attempt=True):
            return True
        if clock() >= deadline:
            return False
        sleep(interval)


_requests = request_table()
_blocked_project = (
    sa.select(_requests.c.request_id)
    .where(
        _requests.c.project_id == sa.bindparam("project_id"),
        _requests.c.state.in_(("deleting", "failed", "deleted")),
    )
    .limit(1)
)


def ensure_available(connection, project_id: str) -> None:
    blocked = connection.execute(_blocked_project, {"project_id": project_id}).first()
    if blocked:
        raise ConflictError("Проект удаляется или уже удалён администратором")


@contextmanager
def operation(engine, project_id: str | None):
    with engine.begin() as connection:
        lock(connection, "kraken:storage", shared=True)
        if project_id is not None:
            lock(connection, f"project:{project_id}", shared=True)
            ensure_available(connection, project_id)
        yield


class DeletionRequests:
    def __init__(self, engine) -> None:
        self.engine = engine
        self.table = request_table()

    def record_transfer(self, digest: str, context) -> None:
        from sqlalchemy.dialects.postgresql import insert

        if not context or not context.get("project"):
            raise ValueError("Project context is required for a transfer")
        table = sa.table(
            "project_transfer_blobs", sa.column("project_id", sa.Uuid(as_uuid=False)), sa.column("sha256", sa.Text)
        )
        with self.engine.begin() as connection:
            connection.execute(
                insert(table).values(project_id=str(context["project"]), sha256=digest).on_conflict_do_nothing()
            )

    def list(self, project_id: str | None = None) -> list[dict]:
        query = sa.select(self.table).order_by(self.table.c.requested_at.desc())
        if project_id is not None:
            query = query.where(self.table.c.project_id == project_id)
        with self.engine.connect() as connection:
            return [dict(row) for row in connection.execute(query).mappings()]

    def request(self, project_id: str, project_name: str, actor_id: str, reason: object = "") -> dict:
        normalized = normalize_deletion_reason(reason)
        with self.engine.begin() as connection:
            lock(connection, f"deletion-request:{project_id}")
            ensure_available(connection, project_id)
            existing = (
                connection.execute(
                    sa.select(self.table).where(
                        self.table.c.project_id == project_id,
                        self.table.c.state == "pending",
                    )
                )
                .mappings()
                .first()
            )
            if existing:
                current = dict(existing)
                if normalized and normalized != str(current.get("reason") or ""):
                    now = datetime.now(UTC)
                    connection.execute(
                        self.table.update()
                        .where(
                            self.table.c.request_id == current["request_id"],
                        )
                        .values(reason=normalized, updated_at=now)
                    )
                    current["reason"] = normalized
                    current["updated_at"] = now
                return current
            now = datetime.now(UTC)
            row = {
                "request_id": str(uuid4()),
                "project_id": project_id,
                "project_name": project_name,
                "requested_by": actor_id,
                "requested_at": now,
                "updated_at": now,
                "state": "pending",
                "plan": {},
                "completed": [],
                "error": "",
                "reason": normalized,
            }
            connection.execute(self.table.insert().values(**row))
            return row

    def update_reason(self, request_id: str, reason: object) -> str:
        normalized = normalize_deletion_reason(reason)
        with self.engine.begin() as connection:
            result = connection.execute(
                self.table.update()
                .where(
                    self.table.c.request_id == request_id,
                    self.table.c.state.in_(("pending", "deleting", "failed")),
                )
                .values(reason=normalized, updated_at=datetime.now(UTC))
            )
            if result.rowcount != 1:
                raise ConflictError("Заявка уже обработана")
        return normalized

    def reject(self, request_id: str) -> None:
        with self.engine.begin() as connection:
            result = connection.execute(
                self.table.update()
                .where(
                    self.table.c.request_id == request_id,
                    self.table.c.state == "pending",
                )
                .values(state="rejected", updated_at=datetime.now(UTC))
            )
            if result.rowcount != 1:
                raise ConflictError("Заявка уже обработана")


@dataclass(eq=False)
class _ReadBarrier:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    started: float = field(default_factory=time.monotonic)
    requests: int = 0
    guard: AbstractContextManager | None = None


class ProjectOperationMiddleware:
    """Hold the barrier until the entire response/stream has completed."""

    def __init__(self, app, engine) -> None:
        import anyio

        self.app = app
        self.engine = _gate_engine(engine.url)
        self._readers: dict[str, _ReadBarrier] = {}
        self._barrier_slots = anyio.CapacityLimiter(max(1, self.engine.pool.size() * 2))

    @asynccontextmanager
    async def _barrier(self, project, *, share):
        import anyio

        if not share:
            guard = operation(self.engine, project)
            await anyio.to_thread.run_sync(guard.__enter__)
            try:
                yield
            finally:
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(guard.__exit__, None, None, None)
            return
        # Concurrent matrix reads need the same shared PostgreSQL locks. The
        # connection is only used on entry and exit, never by the readers.
        lease = self._readers.get(project)
        if lease is None or time.monotonic() - lease.started >= 0.25:
            lease = _ReadBarrier()
            self._readers[project] = lease
        lease.requests += 1
        try:
            async with lease.lock:
                if lease.guard is None:
                    await self._barrier_slots.acquire_on_behalf_of(lease)
                    try:
                        guard = operation(self.engine, project)
                        await anyio.to_thread.run_sync(guard.__enter__)
                        lease.guard = guard
                    except BaseException:
                        self._barrier_slots.release_on_behalf_of(lease)
                        raise
            yield
        finally:
            lease.requests -= 1
            if not lease.requests:
                if self._readers.get(project) is lease:
                    del self._readers[project]
                if lease.guard is not None:
                    try:
                        with anyio.CancelScope(shield=True):
                            await anyio.to_thread.run_sync(lease.guard.__exit__, None, None, None)
                    finally:
                        self._barrier_slots.release_on_behalf_of(lease)

    async def __call__(self, scope, receive, send) -> None:
        import anyio
        from starlette.responses import JSONResponse

        path = scope.get("path", "").split("/")
        if scope["type"] != "http" or len(path) < 4 or path[1:3] != ["api", "v1"]:
            await self.app(scope, receive, send)
            return
        project_id = None
        creating = path[3:] == ["projects"] and scope.get("method") == "POST"
        if len(path) >= 5 and path[3] == "projects":
            try:
                from uuid import UUID

                project_id = str(UUID(path[4]))
            except ValueError:
                await self.app(scope, receive, send)
                return
        elif len(path) > 5 and path[3:5] == ["agent", "jobs"]:
            from uuid import UUID

            try:
                job_id = str(UUID(path[5]))
            except ValueError:
                await JSONResponse({"detail": "Invalid job ID"}, status_code=422)(scope, receive, send)
                return

            def lookup():
                with self.engine.connect() as connection:
                    return connection.execute(
                        sa.text("SELECT project_id FROM background_jobs WHERE job_id = :job"), {"job": job_id}
                    ).scalar()

            project_id = await anyio.to_thread.run_sync(lookup)
        if project_id is None and not creating:
            await self.app(scope, receive, send)
            return
        matrix_read = (
            scope["method"] == "GET"
            and len(path) == 6
            and path[3] == "projects"
            and path[5]
            in {
                "viewport",
                "viewport-mosaic",
                "matrix-raster-index",
                "matrix-raster-window",
                "matrix-raster-page",
                "matrix-raster-pages",
            }
        )
        guard = self._barrier(project_id, share=matrix_read)
        waiting = time.monotonic()
        try:
            await guard.__aenter__()
        except ConflictError as exc:
            await JSONResponse({"detail": str(exc)}, status_code=409)(scope, receive, send)
            return
        acquired = time.monotonic()
        scope[BARRIER_MS_KEY] = (acquired - waiting) * 1000
        try:
            token = _STORAGE_GUARDS.set(_STORAGE_GUARDS.get() | {_storage_key(self.engine)})
            try:
                await self.app(scope, receive, send)
            finally:
                _STORAGE_GUARDS.reset(token)
        finally:
            await guard.__aexit__(None, None, None)
