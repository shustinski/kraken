"""Coalesce progress from a blocking file operation without queuing one message per file."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from threading import Event
from time import monotonic
from typing import Any

import anyio

from kraken_core.transfer_progress import FileProgress
from kraken_server.services import ConflictError, ForbiddenError, NotFoundError, ValidationError


_STATUS = {ValidationError: 422, NotFoundError: 404, ConflictError: 409, ForbiddenError: 403}


async def progress_lines(
    operation: Callable[[FileProgress, Event], Any],
    limiter,
    *,
    initial: str,
) -> AsyncIterator[bytes]:
    cancelled = Event()
    started = False
    latest = (0, 0, initial)

    def report(done: int, total: int, label: str) -> None:
        nonlocal latest
        latest = (done, total, label)

    async def run():
        nonlocal started
        async with limiter:
            started = True
            if not cancelled.is_set():
                return await anyio.to_thread.run_sync(operation, report, cancelled)

    def line(event):
        return (json.dumps(event) + "\n").encode("utf-8")

    task = asyncio.create_task(run())
    try:
        sent = None
        last_update = monotonic()
        while not task.done():
            await asyncio.wait({task}, timeout=0.15)
            current = latest
            if current != sent or monotonic() - last_update >= 2:
                yield line({"progress": current})
                sent, last_update = current, monotonic()
        try:
            result = task.result()
        except (ValidationError, NotFoundError, ConflictError, ForbiddenError) as exc:
            status = next(code for kind, code in _STATUS.items() if isinstance(exc, kind))
            yield line({"error": str(exc), "status": status})
        except Exception:
            logging.getLogger(__name__).exception("File operation failed")
            yield line({"error": "Операция прервана. Подробности в журнале сервера.", "status": 500})
        else:
            yield line({"result": result})
    finally:
        cancelled.set()
        if not task.done():
            if not started:
                task.cancel()
            # The caller owns staging files until the last worker has released them.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(task, return_exceptions=True)
