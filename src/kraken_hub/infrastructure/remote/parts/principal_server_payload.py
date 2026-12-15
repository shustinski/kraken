"""remote_client: principal server payload.

The mapping itself lives in the application layer so inner layers can reuse it
without importing a remote adapter; this module re-exports it to keep the public
path used by the remote client and existing callers.
"""
from __future__ import annotations

from kraken_hub.application.principal_payload import (
    _principal_from_server_payload as _principal_from_server_payload,
)
