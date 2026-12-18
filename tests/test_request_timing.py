from __future__ import annotations

import logging
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from kraken_server.app import create_app
from kraken_server.interface.http import request_timing
from kraken_server.services import InMemoryServerServices


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _captured() -> _Capture:
    handler = _Capture()
    request_timing.LOGGER.addHandler(handler)
    return handler


@pytest.fixture
def client():
    return TestClient(create_app(services=InMemoryServerServices(), development=True))


def test_flag_is_off_without_the_environment_variable(monkeypatch) -> None:
    monkeypatch.delenv("KRAKEN_REQUEST_TIMING", raising=False)
    assert request_timing.enabled() is False
    for value in ("1", "true", "TRUE", "yes"):
        monkeypatch.setenv("KRAKEN_REQUEST_TIMING", value)
        assert request_timing.enabled() is True
    for value in ("", "0", "false", "off"):
        monkeypatch.setenv("KRAKEN_REQUEST_TIMING", value)
        assert request_timing.enabled() is False


def test_timing_line_names_every_phase(client, monkeypatch) -> None:
    monkeypatch.setenv("KRAKEN_REQUEST_TIMING", "1")
    handler = _captured()
    try:
        assert client.get("/api/v1/health").status_code == 200
    finally:
        request_timing.LOGGER.removeHandler(handler)
    assert len(handler.messages) == 1
    line = handler.messages[0]
    assert "GET /api/v1/health → 200" in line
    for field in ("total=", "handler=", "journal="):
        assert field in line


def test_nothing_is_logged_while_the_flag_is_off(client, monkeypatch) -> None:
    monkeypatch.delenv("KRAKEN_REQUEST_TIMING", raising=False)
    handler = _captured()
    try:
        assert client.get("/api/v1/health").status_code == 200
    finally:
        request_timing.LOGGER.removeHandler(handler)
    assert handler.messages == []


def test_slow_barrier_counts_toward_total_and_pool_diagnostics(monkeypatch):
    monkeypatch.setattr(request_timing, "perf_counter", lambda: 1.01)
    handler = _captured()
    try:
        request_timing.report("GET", "/example", 200, started=1.0, handler_ms=10, barrier_ms=200, busy=lambda: "busy")
    finally:
        request_timing.LOGGER.removeHandler(handler)
    assert "total=210.0ms" in handler.messages[0]
    assert "busy" in handler.messages[0]


def test_project_barrier_publishes_its_wait_for_the_request_line(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    from kraken_server import project_deletion as deletion

    class _Guard:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    seen: dict = {}

    async def inner(scope, _receive, _send) -> None:
        seen["path"] = scope["path"]

    middleware = object.__new__(deletion.ProjectOperationMiddleware)
    middleware.app = inner
    middleware.engine = SimpleNamespace(url=SimpleNamespace(host="db", port=5432, database="kraken"))
    middleware._readers = {}
    monkeypatch.setattr(deletion.ProjectOperationMiddleware, "_barrier", lambda self, project, *, share: _Guard())

    scope: dict[str, Any] = {
        "type": "http",
        "method": "GET",
        "path": "/api/v1/projects/6f1e0f0e-1111-2222-3333-444444444444/acl/me",
    }
    asyncio.run(middleware(scope, None, None))

    assert seen["path"] == scope["path"]
    assert scope[deletion.BARRIER_MS_KEY] >= 0
