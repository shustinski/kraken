"""Text for the status-bar account indicator shown at the bottom of Hub.

The employee must always see which account is active: the local workstation
login and, when connected, the account on the Kraken server. The summary is a
single string; the first line is rendered by the shell as the clickable
"profile" link, the optional second line carries the server detail. Keeping the
format here (rather than inline in the startup code) lets the same string be
produced on first paint and on every server-connection change.
"""

from __future__ import annotations

from typing import Any


def format_session_summary(local_display_name: object, connection: Any, status: str = "") -> str:
    """Return the two-line summary text (``link line`` / ``detail line``).

    ``connection`` is a ``ServerConnectionSummary`` (or any object exposing
    ``base_url`` plus ``account_display_name``/``account_subject``), or ``None``
    when no server is connected. ``status`` is the live sync status; ``
    "auth_expired"`` marks the server session as finished.
    """
    local = str(local_display_name or "").strip()
    head = f"Локальный вход: {local}" if local else "Локальный вход"
    if connection is None:
        return head
    base_url = str(getattr(connection, "base_url", "") or "").rstrip("/")
    server = str(getattr(connection, "account_display_name", "") or "").strip()
    if not server:
        server = str(getattr(connection, "account_subject", "") or "").strip()
    detail = f"Сервер: {server} @ {base_url}" if server else f"Сервер: {base_url}"
    if str(status) == "auth_expired":
        detail += " — сессия завершена"
    return f"{head}\n{detail}"


def refresh_shell_session_summary(shell: Any, session: Any, service: Any, status: str = "") -> None:
    """Push the current account summary into the shell's status bar.

    Reads defensively so the same call is safe from startup, status callbacks
    and optional controller collaborators.
    """
    setter = getattr(shell, "set_session_summary", None)
    if not callable(setter):
        return
    principal = getattr(session, "principal", None)
    local_name = getattr(principal, "display_name", "")
    connection = getattr(service, "server_connection", None)
    setter(format_session_summary(local_name, connection, status))
