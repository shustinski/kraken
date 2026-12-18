"""A plugin worker and the interactive Hub must not fight for the same CPU priority."""

from __future__ import annotations

import hashlib
import os
import sys

import pytest

from kraken_agent.jobs import DurableJobStore, StagingWorkspace
from kraken_agent.runner import PluginProcessSpec, PluginRegistry, SubprocessPluginRunner
from tests.test_agent_execution_safety import manifest

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

# The worker reports its own scheduling class, so the test measures what Windows
# gave the process instead of what the code passed to Popen. A failed lookup is
# written as a negative number to tell "no class" apart from a class value.
_REPORT_PRIORITY = "\n".join(
    [
        "import ctypes, os",
        "from ctypes import wintypes",
        "kernel32 = ctypes.windll.kernel32",
        "kernel32.GetCurrentProcess.restype = wintypes.HANDLE",
        "kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]",
        "kernel32.GetPriorityClass.restype = wintypes.DWORD",
        "handle = kernel32.GetCurrentProcess()",
        "priority = kernel32.GetPriorityClass(handle) or -kernel32.GetLastError()",
        "path = os.path.join(os.environ['KRAKEN_STAGING_ROOT'], 'priority-class.txt')",
        "open(path, 'w').write(str(priority))",
    ]
)


def _worker_priority(tmp_path, *, interactive: bool) -> int:
    store = DurableJobStore(tmp_path / "jobs.sqlite3")
    store.enqueue(manifest())
    source = tmp_path / "input.png"
    source.write_bytes(b"data")
    workspace = StagingWorkspace(tmp_path / "staging", "job-1")
    workspace.create()
    workspace.stage_file(source, "inputs/1.png", expected_sha256=hashlib.sha256(b"data").hexdigest())
    registry = PluginRegistry(
        {
            "frames.vectorize.v1": PluginProcessSpec(
                "frames.vectorize.v1",
                (sys.executable, "-c", _REPORT_PRIORITY),
                interactive=interactive,
            ),
        }
    )
    assert SubprocessPluginRunner(store, tmp_path / "staging", registry).run_once() is True
    priority = int((workspace.path / "priority-class.txt").read_text())
    assert priority > 0, f"GetPriorityClass failed with WinError {-priority}"
    return priority


@pytest.mark.skipif(os.name != "nt", reason="Priority classes are a Windows scheduling concept")
def test_unattended_plugin_work_yields_cpu_to_the_hub_that_started_it(tmp_path) -> None:
    assert _worker_priority(tmp_path, interactive=False) == BELOW_NORMAL_PRIORITY_CLASS


@pytest.mark.skipif(os.name != "nt", reason="Priority classes are a Windows scheduling concept")
def test_plugin_the_person_is_driving_keeps_normal_priority(tmp_path) -> None:
    assert _worker_priority(tmp_path, interactive=True) != BELOW_NORMAL_PRIORITY_CLASS
