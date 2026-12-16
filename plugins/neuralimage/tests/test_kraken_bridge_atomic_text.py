"""Regression tests for the atomic progress-file writer used by the Kraken bridge.

The compute agent polls progress.json while a headless job runs. On Windows a
rename that targets a file the reader still has open raises AccessDenied, which
previously aborted an otherwise healthy training run.
"""

from __future__ import annotations

import os
import threading
import time

import pytest

from neuralimage.kraken_bridge import _atomic_text


def test_atomic_text_writes_payload(tmp_path):
    target = tmp_path / "progress.json"
    _atomic_text(target, '{"fraction": 0.5}')
    assert target.read_text(encoding="utf-8") == '{"fraction": 0.5}'


@pytest.mark.skipif(os.name != "nt", reason="Windows keeps deleted-but-open files shareable")
def test_atomic_text_survives_concurrent_reader(tmp_path):
    """A rename racing a held reader handle must retry instead of failing."""

    target = tmp_path / "progress.json"
    _atomic_text(target, "first")

    handle = os.open(target, os.O_RDONLY)
    released = threading.Event()

    def release_later() -> None:
        time.sleep(0.15)
        os.close(handle)
        released.set()

    threading.Thread(target=release_later, daemon=True).start()
    try:
        _atomic_text(target, "second")
    finally:
        released.wait(timeout=5)
    assert target.read_text(encoding="utf-8") == "second"
