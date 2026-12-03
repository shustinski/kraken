"""Authenticated requests to an explicitly enabled Kraken UI session."""

from __future__ import annotations

import json
import time
from pathlib import Path

from PyQt6.QtNetwork import QLocalSocket

from .live_registry import LiveSession, ProcessRegistration, read_live_session

MAX_RESPONSE_BYTES = 64 * 1024 * 1024


class EndpointUnavailable(ConnectionError):
    """The request was not dispatched because the local socket did not connect."""


def _send(process: ProcessRegistration, token: str, payload: dict, timeout_ms: int) -> dict:
    socket = QLocalSocket()
    try:
        socket.connectToServer(process.socket_name)
        if not socket.waitForConnected(timeout_ms):
            raise EndpointUnavailable(f"{process.kind} endpoint unavailable: {socket.errorString()}")
        socket.write(json.dumps({**payload, "token": token}, ensure_ascii=False).encode("utf-8") + b"\n")
        if not socket.waitForBytesWritten(timeout_ms):
            raise TimeoutError(f"{process.kind} request was not sent")
        deadline = time.monotonic() + timeout_ms / 1000
        while not socket.canReadLine():
            if socket.bytesAvailable() > MAX_RESPONSE_BYTES:
                raise ValueError("Kraken response is too large")
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0 or not socket.waitForReadyRead(remaining):
                raise TimeoutError(f"{process.kind} did not answer")
        raw = bytes(socket.readLine())
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("Kraken response is too large")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Invalid Kraken response")
        if result.get("error") in {"unauthorized", "disabled"}:
            raise ConnectionError(f"{process.kind} rejected or revoked the live capability")
        return result
    finally:
        socket.close()


def _connect_with_retry(process: ProcessRegistration, token: str, payload: dict, timeout_ms: int) -> dict:
    for attempt in range(3):
        try:
            return _send(process, token, payload, timeout_ms)
        except EndpointUnavailable:
            if attempt == 2:
                raise
            time.sleep(0.15)
    raise AssertionError("Unreachable")


class LiveClient:
    def __init__(self, root: Path | None = None, *, timeout_ms: int = 700) -> None:
        self.root = root
        self.timeout_ms = timeout_ms

    def _session(self) -> LiveSession:
        session = read_live_session(self.root)
        if session is None:
            raise ConnectionError("No enabled Kraken live session")
        return session

    def _hub(self, session: LiveSession) -> ProcessRegistration:
        hub = next((process for process in session.processes if process.kind == "hub"), None)
        if hub is None:
            raise ConnectionError("Hub registration is missing")
        try:
            _connect_with_retry(hub, session.token, {"op": "inspect"}, self.timeout_ms)
        except (ConnectionError, TimeoutError, ValueError) as exc:
            raise ConnectionError("Hub live control is unavailable") from exc
        return hub

    def list_targets(self) -> list[dict]:
        session = self._session()
        hub = self._hub(session)
        targets = []
        for process in session.processes:
            try:
                result = _connect_with_retry(process, session.token, {"op": "inspect"}, self.timeout_ms)
            except ConnectionError, TimeoutError, ValueError:
                if process == hub:
                    raise ConnectionError("Hub live control is unavailable") from None
                continue
            targets.append(
                {
                    "process_id": process.process_id,
                    "kind": process.kind,
                    "pid": process.pid,
                    "windows": [
                        {"id": window["id"], "instance_id": window["instance_id"], "title": window["title"]}
                        for window in result.get("windows", [])
                    ],
                }
            )
        return targets

    def request(self, process_id: str, payload: dict) -> dict:
        session = self._session()
        self._hub(session)
        process = next((item for item in session.processes if item.process_id == process_id), None)
        if process is None:
            raise ValueError("Unknown or stale process ID")
        return _connect_with_retry(process, session.token, payload, self.timeout_ms)
