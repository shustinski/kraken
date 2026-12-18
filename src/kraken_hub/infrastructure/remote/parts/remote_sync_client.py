"""remote_client: remote sync client."""
from __future__ import annotations
import json
import threading
from collections.abc import Callable, Mapping
from typing import Any
from kraken_hub.application.workspace import (
    ProjectEventWake,
)

from kraken_hub.infrastructure.remote.parts.module_state import LOGGER

# The server rejects a dead session at the WS handshake (401/403) or closes
# an unauthenticated socket with 4401 before accept. Retrying those is futile:
# only a fresh sign-in can produce a usable token.
_AUTH_REJECT_STATUSES = frozenset({401, 403})
_AUTH_EXPIRED_CLOSE_CODE = 4401

class RemoteSyncClient:
    """Background WebSocket subscriber that emits ProjectEventWake callbacks.

    When the server rejects the session token the worker stops for good and
    ``on_auth_expired`` fires exactly once; the same client never reconnects,
    a re-login installs a new client. Ordinary transport failures retry with
    an exponential backoff between ``retry_base_seconds`` and
    ``retry_max_seconds``.
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str,
        on_event: Callable[[ProjectEventWake], None],
        on_catalog: Callable[[], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_auth_expired: Callable[[], None] | None = None,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 30.0,
    ) -> None:
        self._ws_url = self._to_ws_url(base_url)
        self._token = token
        self._on_event = on_event
        self._on_catalog = on_catalog
        self._on_status = on_status
        self._on_auth_expired = on_auth_expired
        self._retry_base_seconds = float(retry_base_seconds)
        self._retry_max_seconds = float(retry_max_seconds)
        self._auth_expired = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._ws: Any = None
        self._subscribed: set[str] = set()
        self._catalog = False

    @staticmethod
    def _to_ws_url(base_url: str) -> str:
        if base_url.startswith("https://"):
            return (
                "wss://" + base_url.removeprefix("https://").rstrip("/") + "/api/v1/ws"
            )
        if base_url.startswith("http://"):
            return "ws://" + base_url.removeprefix("http://").rstrip("/") + "/api/v1/ws"
        return base_url.rstrip("/") + "/api/v1/ws"

    def start(self) -> None:
        if self._auth_expired.is_set():
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._status("reconnecting")
        self._thread = threading.Thread(
            target=self._run, name="kraken-remote-ws", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except (OSError, RuntimeError):
                LOGGER.exception("Failed to close Kraken remote WebSocket")
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._status("offline")

    def _status(self, value: str) -> None:
        if self._on_status is not None:
            self._on_status(value)

    def subscribe_project(self, project_id: str) -> None:
        self._subscribed.add(str(project_id))
        self._send({"type": "subscribe", "project_id": str(project_id)})

    def unsubscribe_project(self, project_id: str) -> None:
        self._subscribed.discard(str(project_id))
        self._send({"type": "unsubscribe", "project_id": str(project_id)})

    def subscribe_catalog(self) -> None:
        self._catalog = True
        self._send({"type": "subscribe", "catalog": True})

    def _send(self, message: Mapping[str, object]) -> None:
        ws = self._ws
        if ws is None:
            return
        with self._send_lock:
            try:
                ws.send(json.dumps(dict(message)))
            except (OSError, RuntimeError):
                LOGGER.exception("Failed to send Kraken remote subscription")

    def _run(self) -> None:
        try:
            from websocket import WebSocketApp, WebSocketBadStatusException  # type: ignore
        except ImportError:
            self._status("offline")
            return

        def expire_auth() -> None:
            # Called only from this worker thread, so the event doubles as
            # the exactly-once guard for the callback.
            if self._auth_expired.is_set():
                return
            self._auth_expired.set()
            self._status("auth_expired")
            if self._on_auth_expired is not None:
                self._on_auth_expired()

        def on_message(_ws: Any, message: str) -> None:
            try:
                payload = json.loads(message)
            except (json.JSONDecodeError, TypeError):
                return
            kind = str(payload.get("type", ""))
            if kind == "project_event":
                wake = ProjectEventWake(
                    project_id=str(payload.get("project_id", "")),
                    event_type=str(payload.get("event_type", "")),
                    event_id=str(payload.get("event_id", "")),
                    position=(
                        None
                        if payload.get("position") is None
                        else int(payload["position"])
                    ),
                    revision=(
                        None
                        if payload.get("revision") is None
                        else int(payload["revision"])
                    ),
                    stream_id=str(payload.get("stream_id", "")),
                    entity_kind=str(payload.get("entity_kind", "")),
                    entity_id=str(payload.get("entity_id", "")),
                )
                if wake.project_id:
                    self._on_event(wake)
            elif kind == "catalog_changed" and self._on_catalog is not None:
                self._on_catalog()
            elif kind == "directory_changed" and self._on_catalog is not None:
                self._on_catalog()
            elif kind in {"error", "authorization.denied"}:
                LOGGER.warning("Kraken remote WebSocket %s: %s", kind, payload)

        def on_open(ws: Any, opened: threading.Event) -> None:
            opened.set()
            self._ws = ws
            if self._catalog:
                self._send({"type": "subscribe", "catalog": True})
            for project_id in list(self._subscribed):
                self._send({"type": "subscribe", "project_id": project_id})
            self._status("synchronized")
            # A reconnect may have missed wake messages. REST snapshots are
            # authoritative, so force a catalog/project refresh on every open.
            if self._on_catalog is not None:
                self._on_catalog()

        def on_close(_ws: Any, close_status_code: Any = None, *_args: object) -> None:
            self._ws = None
            if close_status_code == _AUTH_EXPIRED_CLOSE_CODE:
                expire_auth()
                return
            if not self._stop.is_set() and not self._auth_expired.is_set():
                self._status("reconnecting")

        def on_error(_ws: Any, exc: BaseException) -> None:
            # websocket-client routes the rejected handshake here instead of
            # letting run_forever raise: 401/403 means the session is dead.
            if (
                isinstance(exc, WebSocketBadStatusException)
                and exc.status_code in _AUTH_REJECT_STATUSES
            ):
                expire_auth()
            else:
                LOGGER.warning("Kraken remote WebSocket error: %s", exc)

        initial_delay = min(self._retry_base_seconds, self._retry_max_seconds)
        delay = initial_delay
        while not self._stop.is_set() and not self._auth_expired.is_set():
            opened = threading.Event()
            app = WebSocketApp(
                self._ws_url,
                header=[f"Authorization: Bearer {self._token}"],
                on_message=on_message,
                on_open=lambda ws: on_open(ws, opened),
                on_close=on_close,
                on_error=on_error,
            )
            try:
                app.run_forever(ping_interval=20, ping_timeout=10)
            except (OSError, RuntimeError):
                LOGGER.exception("Kraken remote WebSocket loop failed")
            except WebSocketBadStatusException as exc:
                if exc.status_code in _AUTH_REJECT_STATUSES:
                    expire_auth()
                else:
                    LOGGER.warning("Kraken remote WebSocket handshake failed: %s", exc)
            if self._auth_expired.is_set():
                break
            if opened.is_set():
                delay = initial_delay
            if self._stop.wait(delay):
                break
            delay = min(delay * 2, self._retry_max_seconds)
