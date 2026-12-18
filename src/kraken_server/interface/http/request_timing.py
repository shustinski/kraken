"""Temporary per-request phase timing used to explain slow requests.

Set ``KRAKEN_REQUEST_TIMING=1`` in the server environment to log one line per
API request with the time the barrier needed, the time the route handler
needed, and the time the operation journal needed. Lines above ``_SLOW_MS``
also report thread-pool and database-pool occupancy, which is where a request
waits when the machine is busy. Remove this module once the tail latency is
explained.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from time import perf_counter

LOGGER = logging.getLogger("kraken.request_timing")
_SLOW_MS = 150.0
_DISABLED = {"", "0", "false", "no", "off"}


def enabled() -> bool:
    return os.environ.get("KRAKEN_REQUEST_TIMING", "").strip().lower() not in _DISABLED


def report(
    method: str,
    path: str,
    status_code: int,
    *,
    started: float,
    handler_ms: float,
    barrier_ms: float | None = None,
    journal_ms: float | None = None,
    busy: Callable[[], str] | None = None,
) -> None:
    """Time to response headers, including the outer project barrier wait."""
    total_ms = (perf_counter() - started) * 1000 + (barrier_ms or 0.0)
    parts = [
        f"{method} {path} → {status_code}",
        f"total={total_ms:.1f}ms",
        f"handler={handler_ms:.1f}ms",
    ]
    if barrier_ms is not None:
        parts.append(f"barrier={barrier_ms:.1f}ms")
    if journal_ms is not None:
        parts.append(f"journal={journal_ms:.1f}ms")
    if total_ms >= _SLOW_MS and busy is not None:
        try:
            occupied = busy()
        except Exception:
            LOGGER.debug("Could not inspect server pool occupancy", exc_info=True)
            occupied = ""
        if occupied:
            parts.append(occupied)
    _logger().info("%s", " ".join(parts))


def _logger() -> logging.Logger:
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    return LOGGER
