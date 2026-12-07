"""Apply machine limits to the worker process and its descendants."""

from __future__ import annotations

import os

from kraken_core.compute_resources import ComputeResources


def bound_windows_job(memory_mb: int, cpus: list[int]) -> int:
    """The non-inherited handle lives in the lease executor until it exits.

    Windows accounts committed memory for its complete process tree and kills
    remaining descendants when the last handle closes, including after a crash.
    """
    import ctypes
    from kraken_core.process_lifetime import _JobExtendedLimit, _kernel32

    kernel = _kernel32()
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = _JobExtendedLimit()
        limits.BasicLimitInformation.LimitFlags = 0x10 | 0x200 | 0x2000  # affinity, job memory, kill on close
        limits.BasicLimitInformation.Affinity = sum(1 << cpu for cpu in cpus)
        limits.JobMemoryLimit = memory_mb * 1024**2
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
        return job
    except BaseException:
        kernel.CloseHandle(job)
        raise


def apply_executor_limits(resources: ComputeResources) -> None:
    import psutil

    this = psutil.Process()
    cpus = sorted(this.cpu_affinity())[: resources.cpu_threads]
    if len(cpus) < resources.cpu_threads:
        raise ValueError("Requested CPU allocation exceeds available logical CPUs")
    if os.name == "nt":
        bound_windows_job(resources.memory_mb, cpus)
    else:
        this.cpu_affinity(cpus)
