"""Opt-in Qt endpoint owned by an interactive Kraken application process."""

from __future__ import annotations

import os
import logging
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

from .bridge import InspectorBridge
from .live_registry import LiveRegistry, default_registry_root, read_live_session

LIVE_ROOT_ENV = "KRAKEN_LIVE_MCP_ROOT"
LIVE_SESSION_ENV = "KRAKEN_LIVE_MCP_SESSION"
_LOGGER = logging.getLogger(__name__)


class LiveControlHost:
    def __init__(self, kind: str, root: Path | None = None, *, session_id: str | None = None) -> None:
        if kind not in {"hub", "contour", "neuralimage"}:
            raise ValueError(f"Unsupported live process kind: {kind}")
        self.kind = kind
        self.root = root or default_registry_root()
        self.session_id = session_id
        self._registry: LiveRegistry | None = None
        self._bridge: InspectorBridge | None = None
        self._token: str | None = None

    @property
    def is_enabled(self) -> bool:
        if self._bridge is None or self.session_id is None:
            return False
        current = read_live_session(self.root)
        return current is not None and current.session_id == self.session_id and current.token == self._token

    def enable(self) -> None:
        if self._bridge is not None:
            raise RuntimeError("Live control is already enabled")
        registry = LiveRegistry(self.root)
        socket_name = f"kraken-live-{uuid4().hex}"
        try:
            if self.kind == "hub":
                session = registry.start_hub(socket_name)
                self.session_id = session.session_id
            else:
                if not self.session_id:
                    raise ValueError("Plugin live session ID is required")
                session = registry.join_session(self.session_id)
            self._token = session.token
            bridge = InspectorBridge(socket_name, session.token, active=lambda: self.is_enabled)
            if self.kind != "hub":
                registry.register_process(self.kind, socket_name)
            self._registry = registry
            self._bridge = bridge
        except Exception:
            registry.close()
            self._token = None
            raise

    def environment(self) -> dict[str, str]:
        if self.kind != "hub" or not self.is_enabled or self.session_id is None:
            return {}
        return {LIVE_ROOT_ENV: str(self.root), LIVE_SESSION_ENV: self.session_id}

    def disable(self) -> None:
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
        if self._registry is not None:
            self._registry.close()
            self._registry = None
        self._token = None

    def close(self) -> None:
        self.disable()


def start_plugin_control_from_environment(kind: str) -> LiveControlHost | None:
    root = os.environ.get(LIVE_ROOT_ENV)
    session_id = os.environ.get(LIVE_SESSION_ENV)
    if not root and not session_id:
        return None
    if not root or not session_id:
        raise ValueError("Incomplete Kraken live control context")
    host = LiveControlHost(kind, Path(root), session_id=session_id)
    host.enable()
    return host


@contextmanager
def plugin_live_control(kind: str) -> Iterator[LiveControlHost | None]:
    try:
        host = start_plugin_control_from_environment(kind)
    except OSError, RuntimeError, ValueError, ConnectionError:
        _LOGGER.warning("Could not attach %s to Kraken live control", kind, exc_info=True)
        host = None
    try:
        yield host
    finally:
        if host is not None:
            host.close()
