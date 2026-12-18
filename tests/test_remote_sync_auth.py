"""Session-expiry handling in the remote WebSocket reconnect loop.

A dead server session is rejected at the WS handshake (HTTP 403) or with
close code 4401. The client must stop retrying, report status
"auth_expired" and fire on_auth_expired exactly once so the Hub can ask
the employee to sign in again. Ordinary network failures keep retrying
but with an exponential backoff instead of a flat 2-second hammering.
"""
from __future__ import annotations

import pytest
import websocket
from websocket import WebSocketBadStatusException

from kraken_hub.infrastructure.remote.parts import start_sync as start_sync_part
from kraken_hub.infrastructure.remote.parts.remote_sync_client import RemoteSyncClient
from kraken_hub.presentation.qt.parts import login as login_part
from kraken_hub.presentation.qt.parts.poll_agent_jobs import PollAgentJobsMixin


class _GiveUp(Exception):
    """Raised by a fake transport to end the loop of a test that waits forever."""


class _StopRecorder:
    """Replacement for the stop Event that records backoff waits without sleeping."""

    def __init__(self) -> None:
        self.waits: list[float] = []
        self._stopped = False

    def is_set(self) -> bool:
        return self._stopped

    def set(self) -> None:
        self._stopped = True

    def clear(self) -> None:
        self._stopped = False

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        return self._stopped


def _make_client(
    statuses: list[str],
    expired: list[None],
    **overrides: object,
) -> RemoteSyncClient:
    options: dict = {
        "token": "session-token",
        "on_event": lambda wake: None,
        "on_status": statuses.append,
        "on_auth_expired": lambda: expired.append(None),
        "retry_base_seconds": 1.0,
        "retry_max_seconds": 4.0,
    }
    options.update(overrides)
    client = RemoteSyncClient("https://kraken.example", **options)
    client._stop = _StopRecorder()  # type: ignore[method-assign]
    return client


def _install_fake_websocket(monkeypatch, behavior) -> list:
    """Route the lazy `from websocket import WebSocketApp` inside _run to a fake."""
    created: list = []

    class FakeWebSocketApp:
        def __init__(self, url, **handlers):
            self.url = url
            self.handlers = handlers
            created.append(self)

        def run_forever(self, **_options):
            return behavior(self, created.index(self))

        def close(self) -> None:
            pass

    monkeypatch.setattr(websocket, "WebSocketApp", FakeWebSocketApp)
    return created


def test_long_outage_keeps_retrying_at_the_configured_limit(monkeypatch):
    client = _make_client([], [])

    def disconnect(app, index):
        if index == 1100:
            client._stop.set()

    _install_fake_websocket(monkeypatch, disconnect)
    client._run()
    assert client._stop.waits[:3] == [1.0, 2.0, 4.0]
    assert client._stop.waits[-1] == 4.0


def _reject_handshake(app, status_code: int) -> None:
    error = WebSocketBadStatusException(f"Handshake status {status_code}", status_code=status_code)
    app.handlers["on_error"](app, error)
    # websocket-client tears the app down after a rejected handshake.
    app.handlers["on_close"](app, None, None)


@pytest.mark.parametrize("status_code", [401, 403])
def test_handshake_rejection_stops_retry_loop_and_notifies_once(monkeypatch, status_code):
    statuses: list[str] = []
    expired: list[None] = []

    def behavior(app, index):
        if index == 0:
            _reject_handshake(app, status_code)
        # Any further attempt would mean an endless reconnect: leave it as a
        # plain no-op and assert on the created-app count instead.

    created = _install_fake_websocket(monkeypatch, behavior)
    client = _make_client(statuses, expired)
    client._run()

    assert len(created) == 1, "auth rejection must not retry the handshake"
    assert expired == [None], "on_auth_expired must fire exactly once"
    assert statuses == ["auth_expired"]
    assert client._stop.waits == [], "the loop must exit before waiting to reconnect"


def test_close_code_4401_stops_retry_loop_and_notifies_once(monkeypatch):
    statuses: list[str] = []
    expired: list[None] = []

    def behavior(app, index):
        if index == 0:
            app.handlers["on_close"](app, 4401, "session expired")

    created = _install_fake_websocket(monkeypatch, behavior)
    client = _make_client(statuses, expired)
    client._run()

    assert len(created) == 1
    assert expired == [None]
    assert statuses == ["auth_expired"]


def test_start_does_not_restart_a_client_with_expired_session(monkeypatch):
    statuses: list[str] = []
    expired: list[None] = []

    def behavior(app, index):
        _reject_handshake(app, 403)

    created = _install_fake_websocket(monkeypatch, behavior)
    client = RemoteSyncClient(
        "https://kraken.example",
        token="session-token",
        on_event=lambda wake: None,
        on_status=statuses.append,
        on_auth_expired=lambda: expired.append(None),
        retry_base_seconds=0.01,
    )
    client.start()
    assert client._thread is not None
    client._thread.join(timeout=5.0)
    assert not client._thread.is_alive(), "worker thread must terminate after auth rejection"
    assert expired == [None]

    dead_thread = client._thread
    client.start()
    assert client._thread is dead_thread, "expired clients must not spawn a new worker"
    assert len(created) == 1


def test_generic_failure_retries_with_exponential_backoff(monkeypatch):
    statuses: list[str] = []
    expired: list[None] = []

    def behavior(app, index):
        if index >= 5:
            raise _GiveUp("test end")
        raise OSError("network down")

    created = _install_fake_websocket(monkeypatch, behavior)
    client = _make_client(statuses, expired, retry_base_seconds=1.0, retry_max_seconds=4.0)
    with pytest.raises(_GiveUp):
        client._run()

    assert len(created) == 6, "generic failures keep retrying"
    assert client._stop.waits == [1.0, 2.0, 4.0, 4.0, 4.0]  # type: ignore[attr-defined]
    assert expired == []


def test_backoff_resets_after_successful_open(monkeypatch):
    statuses: list[str] = []
    expired: list[None] = []

    def behavior(app, index):
        if index in {0, 2, 4}:
            app.handlers["on_open"](app)
            return
        if index == 5:
            raise _GiveUp("test end")
        raise OSError("flaky link")

    created = _install_fake_websocket(monkeypatch, behavior)
    client = _make_client(statuses, expired, retry_base_seconds=1.0, retry_max_seconds=30.0)
    with pytest.raises(_GiveUp):
        client._run()

    assert len(created) == 6
    assert client._stop.waits == [1.0, 2.0, 1.0, 2.0, 1.0]  # type: ignore[attr-defined]


def test_start_sync_threads_status_callback_to_the_remote_client(monkeypatch):
    from types import SimpleNamespace

    class _Host(start_sync_part.StartSyncMixin):
        def __init__(self):
            self.base_url = "https://kraken.example"
            self.auth = SimpleNamespace(access_token="session-token")
            self._sync = None
            self._wake_handlers: list = []
            self._catalog_handlers: list = []
            self._status_handlers: list = []

    captured: dict = {}

    class _FakeSync:
        def __init__(self, base_url, **kwargs):
            captured["base_url"] = base_url
            captured.update(kwargs)

        def subscribe_catalog(self) -> None:
            pass

        def start(self) -> None:
            captured["started"] = True

    monkeypatch.setattr(start_sync_part, "RemoteSyncClient", _FakeSync)
    host = _Host()
    received: list[str] = []
    host._status_handlers.append(received.append)

    host.start_sync()

    assert captured["started"] is True
    assert "on_status" in captured, "start_sync must pass a status callback to RemoteSyncClient"
    captured["on_status"]("auth_expired")
    assert received == ["auth_expired"], "auth_expired must reach the registered status handlers"


class _Controller(PollAgentJobsMixin):
    """Minimal stand-in: only the attributes the status observer touches."""

    def __init__(self):
        self.shell = object()
        self.service = object()
        self._change_bus = None
        self._remote_status = "offline"


def test_auth_expired_status_prompts_relogin_with_existing_login(monkeypatch):
    from PyQt6 import QtWidgets

    prompts: list[tuple] = []
    logins: list[tuple] = []

    class _FakeBox:
        @staticmethod
        def information(parent, title, text):
            prompts.append((parent, title, text))

    monkeypatch.setattr(QtWidgets, "QMessageBox", _FakeBox)
    monkeypatch.setattr(login_part, "_login", lambda *args: logins.append(args))

    controller = _Controller()
    controller._on_remote_status("reconnecting")
    assert prompts == [], "ordinary statuses must not prompt for login"

    controller._on_remote_status("auth_expired")

    assert prompts == [(controller.shell, "Kraken", "Сессия на сервере завершена. Войдите снова.")]
    assert logins == [(controller.shell, controller.service)], "the existing login dialog must be reused"
