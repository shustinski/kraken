"""Discovery files for an explicitly enabled, local Kraken UI session."""

from __future__ import annotations

import json
import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from PyQt6.QtNetwork import QLocalSocket

ALLOWED_KINDS = frozenset({"hub", "contour", "neuralimage"})


def default_registry_root() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_RUNTIME_DIR")
    return (Path(base) if base else Path.home() / ".local" / "share") / "Kraken" / "live-mcp"


@dataclass(frozen=True)
class ProcessRegistration:
    process_id: str
    kind: str
    socket_name: str
    pid: int


@dataclass(frozen=True)
class LiveSession:
    session_id: str
    token: str = field(repr=False)
    processes: tuple[ProcessRegistration, ...] = ()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _registration(value: object) -> ProcessRegistration | None:
    if not isinstance(value, dict):
        return None
    try:
        registration = ProcessRegistration(
            process_id=str(value["process_id"]),
            kind=str(value["kind"]),
            socket_name=str(value["socket_name"]),
            pid=int(value["pid"]),
        )
    except KeyError, ValueError, TypeError:
        return None
    if registration.kind not in ALLOWED_KINDS or not registration.process_id or not registration.socket_name:
        return None
    return registration


def read_live_session(root: Path | None = None) -> LiveSession | None:
    root = root or default_registry_root()
    try:
        payload = json.loads((root / "current.json").read_text(encoding="utf-8"))
        session_id = str(payload["session_id"])
        token = str(payload["token"])
        if not re.fullmatch(r"[0-9a-f]{32}", session_id) or not token:
            return None
        directory = root / session_id
        processes = []
        for path in directory.glob("*.json"):
            try:
                registration = _registration(json.loads(path.read_text(encoding="utf-8")))
            except OSError, ValueError, TypeError:
                continue
            if registration is not None:
                processes.append(registration)
        if not any(process.kind == "hub" for process in processes):
            return None
        return LiveSession(session_id, token, tuple(processes))
    except OSError, ValueError, KeyError, TypeError:
        return None


class LiveRegistry:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or default_registry_root()
        self._session_id: str | None = None
        self._token: str | None = None
        self._owns_session = False
        self._owned: list[Path] = []

    def start_hub(self, socket_name: str) -> LiveSession:
        if self._session_id is not None:
            raise RuntimeError("Live control is already enabled")
        existing = read_live_session(self.root)
        if existing is not None:
            for process in existing.processes:
                if process.kind == "hub":
                    probe = QLocalSocket()
                    probe.connectToServer(process.socket_name)
                    connected = probe.waitForConnected(100)
                    probe.close()
                    if connected:
                        raise RuntimeError("Live control is already enabled in another Hub")
        self._session_id = uuid4().hex
        self._token = secrets.token_urlsafe(32)
        self._owns_session = True
        self.register_process("hub", socket_name)
        _atomic_json(self.root / "current.json", {"session_id": self._session_id, "token": self._token})
        return LiveSession(self._session_id, self._token, read_live_session(self.root).processes)

    def join_session(self, session_id: str) -> LiveSession:
        if self._session_id is not None:
            raise RuntimeError("Already attached to a live session")
        current = read_live_session(self.root)
        if current is None or current.session_id != session_id:
            raise ConnectionError("The requested Kraken live session is unavailable")
        self._session_id = current.session_id
        self._token = current.token
        self._owns_session = False
        return current

    def register_process(self, kind: str, socket_name: str) -> ProcessRegistration:
        if self._session_id is None or self._token is None:
            raise RuntimeError("Live control is not enabled")
        if kind not in ALLOWED_KINDS:
            raise ValueError(f"Unsupported live process kind: {kind}")
        if not socket_name:
            raise ValueError("Socket name is required")
        registration = ProcessRegistration(uuid4().hex, kind, socket_name, os.getpid())
        path = self.root / self._session_id / f"{registration.process_id}.json"
        _atomic_json(path, vars(registration))
        self._owned.append(path)
        return registration

    def close(self) -> None:
        current = read_live_session(self.root)
        if self._owns_session and current is not None and current.session_id == self._session_id:
            (self.root / "current.json").unlink(missing_ok=True)
        for path in self._owned:
            path.unlink(missing_ok=True)
        self._owned.clear()
        self._session_id = None
        self._token = None
        self._owns_session = False
