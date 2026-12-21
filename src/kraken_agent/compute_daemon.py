"""Idle plugin daemon. Heavy staging and model code lives in a short-lived executor."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.parse import quote
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from time import monotonic

from kraken_core.compute_resources import PLUGIN_OPERATIONS

from .agent_http import request_json, retryable_transport_error, validate_server_url
from .compute_resources import ComputeResources, apply_executor_limits


LOGGER = logging.getLogger(__name__)
_RETRY_LEASE = 75


@dataclass(frozen=True)
class DaemonProfile:
    server_url: str
    resources: ComputeResources
    token_file: Path | None
    plugins_config: Path | None

    @classmethod
    def load(cls, path: Path, plugin_id: str):
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict) or value.keys() - {"server_url", "resources", "token_file", "plugins_config"}:
            raise ValueError("Unsupported plugin daemon profile")

        def local_path(key):
            if key not in value:
                return None
            if not isinstance(value[key], str) or not value[key].strip():
                raise ValueError(f"Invalid {key} path")
            return (path.parent / value[key]).resolve(strict=True)

        resources = ComputeResources.parse(value["resources"], plugin_id)
        if os.name == "nt" and resources.workers > 61:
            raise ValueError("Windows supports at most 61 Contour worker processes per batch")
        return cls(
            validate_server_url(value["server_url"]),
            resources,
            local_path("token_file"),
            local_path("plugins_config"),
        )

    def token(self) -> str:
        if self.token_file:
            raw = self.token_file.read_bytes()
            if raw.startswith((b"KRAKEN-DPAPI-1\0", b"KRAKEN-PLAIN-1\0")):
                from kraken_server.configuration import unprotect_secret

                token = unprotect_secret(self.token_file)
            else:
                token = raw.decode("utf-8-sig")
        else:
            token = os.getenv("KRAKEN_AGENT_TOKEN", "")
        token = token.strip()
        if not token:
            raise ValueError("Set token_file in the daemon profile or KRAKEN_AGENT_TOKEN")
        return token


def host_identifier() -> str:
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as key:
            identity = winreg.QueryValueEx(key, "MachineGuid")[0]
    else:
        identity = Path("/etc/machine-id").read_text(encoding="ascii").strip()
    if not identity:
        raise ValueError("Missing machine identifier")
    return hashlib.sha256(("kraken.compute.host.v1:" + identity).encode()).hexdigest()[:32]


def hardware_inventory() -> dict:
    from .telemetry import sample_host

    sample = sample_host()
    gpus = sample["gpus"]
    memory_bytes = sample["memory_total_bytes"]
    cpu_name = platform.processor() or platform.machine()
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            LOGGER.debug("CPU model unavailable from Windows registry", exc_info=True)
    return {
        "cpu_name": cpu_name,
        "cpu_count": os.process_cpu_count(),
        "memory_total_bytes": None if memory_bytes is None else int(memory_bytes),
        "gpus": None
        if gpus is None
        else [
            {
                "uuid": gpu["uuid"],
                "name": gpu["name"],
                "memory_total_mib": None if gpu["memory_total_mib"] is None else int(gpu["memory_total_mib"]),
            }
            for gpu in gpus
        ],
    }


@contextmanager
def host_gate(name: str):
    """Machine-wide, crash-released ownership, also across profiles and users."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateMutexW(None, False, "Global\\KrakenCompute-" + name)
        error = ctypes.get_last_error()
        if not handle and error != 5:
            raise ctypes.WinError(error)
        acquired = bool(handle) and error != 183  # ERROR_ALREADY_EXISTS
        try:
            yield acquired
        finally:
            if handle:
                kernel.CloseHandle(handle)
    else:
        import errno

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as guard:
            try:
                guard.bind("\0kraken.compute." + name)
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                yield False
            else:
                yield True


def plugin_registry(plugin_id: str, config: Path | None):
    from .runner import PluginProcessSpec, PluginRegistry

    if config is not None:
        registered = PluginRegistry.from_json(config)
        specs = {}
        for operation in PLUGIN_OPERATIONS[plugin_id]:
            spec = registered.get(operation)
            if spec and "headless" in spec.modes:
                local = (spec.working_directory or config.resolve().parent) / spec.command[0]
                executable = shutil.which(str(local)) or shutil.which(spec.command[0])
                if executable is None:
                    raise ValueError(f"Plugin executable for {operation} is unavailable: {spec.command[0]}")
                specs[operation] = replace(
                    spec, command=(executable, *spec.command[1:]), interactive=False, modes=frozenset({"headless"})
                )
        if not specs:
            raise ValueError(f"No headless operations registered for {plugin_id}")
        return PluginRegistry(specs)
    if getattr(sys, "frozen", False) or find_spec(plugin_id) is None:
        raise ValueError(f"Configure plugins_config with the installed {plugin_id} command")
    module = "contour.worker" if plugin_id == "contour" else "neuralimage"
    command = (sys.executable, "-m", module)
    return PluginRegistry({op: PluginProcessSpec(op, command) for op in PLUGIN_OPERATIONS[plugin_id]})


def daemon_command(plugin_id: str, path: Path, data_dir: Path):
    if getattr(sys, "frozen", False):
        prefix = [sys.executable, "--kraken-agent"]
    else:
        executable = Path(sys.executable)
        hidden = executable.with_name("pythonw.exe")
        prefix = [str(hidden if os.name == "nt" and hidden.is_file() else executable), "-m", "kraken_agent"]
    return [*prefix, "--daemon", plugin_id, "--profile", str(path.resolve()), "--data-dir", str(data_dir.resolve())]


def start_daemon(plugin_id: str, path: Path, data_dir: Path) -> int:
    from kraken_core.process_lifetime import detached_creationflags

    process = subprocess.Popen(
        daemon_command(plugin_id, path, data_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=detached_creationflags(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        start_new_session=os.name != "nt",
    )
    return process.pid


def set_autostart(plugin_id: str, path: Path, data_dir: Path, *, enabled: bool):
    if os.name != "nt":
        raise ValueError("Sign-in startup management requires Windows")
    import winreg

    key_name = r"Software\Microsoft\Windows\CurrentVersion\Run"
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key_name, access=winreg.KEY_SET_VALUE) as key:
        name = f"KrakenCompute-{plugin_id}"
        if enabled:
            command = subprocess.list2cmdline(daemon_command(plugin_id, path, data_dir))
            if len(command) > 260:
                raise ValueError("Windows Run command exceeds 260 characters. Use shorter profile and data paths.")
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, command)
        else:
            try:
                winreg.DeleteValue(key, name)
            except FileNotFoundError:
                return


def _profile_headers(plugin_id: str) -> dict[str, str]:
    # HTTP headers must also work on machines with non-ASCII hostnames.
    return {"X-Kraken-Host": quote(socket.gethostname(), safe=""), "X-Kraken-Plugin": plugin_id}


def execute_lease(message, plugin_id, data_dir):
    if sys.platform.startswith("linux"):
        import ctypes

        # This executor has its own process group. A killed daemon must not
        # leave a scientific worker or its descendants computing unsupervised.
        if os.getpgrp() != os.getpid():
            raise RuntimeError("Expected a private lease executor process group")
        signal.signal(signal.SIGTERM, lambda *_: os.killpg(os.getpid(), signal.SIGKILL))
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "Failed to bind executor to daemon lifetime")
        if os.getppid() != message["daemon_pid"]:
            raise RuntimeError("Daemon exited before executor startup")
    lease = message["lease"]
    profile = DaemonProfile(
        message["server_url"],
        ComputeResources.parse(message["resources"], plugin_id),
        None,
        Path(message["plugins_config"]) if message["plugins_config"] else None,
    )
    token = message["token"]
    from .server_worker import ServerAgentWorker

    try:
        apply_executor_limits(profile.resources)
        worker = ServerAgentWorker(
            server_url=profile.server_url,
            token=token,
            data_dir=data_dir,
            registry=plugin_registry(plugin_id, profile.plugins_config),
            compute_host_id=message["host_id"],
            headers=_profile_headers(plugin_id),
        )
        worker.runner.environment.update(profile.resources.environment())
        if message["gpu_uuid"]:
            worker.runner.environment["CUDA_VISIBLE_DEVICES"] = message["gpu_uuid"]
        worker.store.recover_interrupted()
    except Exception as exc:
        request_json(
            profile.server_url,
            token,
            {**_profile_headers(plugin_id), "X-Kraken-Lease-Claim": lease["lease_claim"]},
            "POST",
            f"/api/v1/agent/jobs/{lease['job_id']}/fail",
            {"error": str(exc)[:10000], "only_if_unpublished": True},
        )
        raise
    worker.run_leased_job(lease)


def _run_executor(command, message, resources, stop):
    """Bound executor lifetime and release all model memory between batches."""
    import psutil

    with subprocess.Popen(
        [*command, "--execute-lease"],
        stdin=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        start_new_session=os.name != "nt",
    ) as process:
        try:
            process.stdin.write(json.dumps(message).encode("utf-8"))
            process.stdin.close()
            while process.poll() is None:
                if stop.wait(0.5):
                    return
                if os.name != "nt":
                    try:
                        root = psutil.Process(process.pid)
                        total = sum(
                            p.memory_info().rss for p in [root, *root.children(recursive=True)] if p.is_running()
                        )
                    except psutil.NoSuchProcess:
                        continue
                    if total > resources.memory_mb * 1024**2:
                        raise MemoryError("Compute process tree exceeded its RAM budget")
            if process.returncode not in (0, _RETRY_LEASE):
                raise ChildProcessError(f"Lease executor exited with code {process.returncode}")
        finally:
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif process.poll() is None:
                process.kill()
            process.wait()


def _poll_once(command, lease_request, token, profile, gpu_uuid, stop) -> bool:
    with host_gate("execution") as acquired:
        if not acquired:
            return False
        lease = request_json(
            profile.server_url, token, {}, "POST", "/api/v1/agent/lease", lease_request, timeout=8
        ).get("job")
        if lease is None:
            return False
        # The child's stdin is private and contains the immutable profile used
        # for this lease. A saved edit applies only after this executor exits.
        message = {
            "lease": lease,
            "daemon_pid": os.getpid(),
            "resources": profile.resources.payload(),
            "server_url": profile.server_url,
            "token": token,
            "gpu_uuid": gpu_uuid,
            "host_id": lease_request["host_id"],
            "plugins_config": str(profile.plugins_config) if profile.plugins_config else None,
        }
        try:
            _run_executor(command, message, profile.resources, stop)
        except (MemoryError, OSError) as exc:
            if stop.is_set():
                return True
            headers = _profile_headers(lease_request["plugin_id"]) if "plugin_id" in lease_request else {}
            try:
                request_json(
                    profile.server_url,
                    token,
                    {**headers, "X-Kraken-Lease-Claim": lease["lease_claim"]},
                    "POST",
                    f"/api/v1/agent/jobs/{lease['job_id']}/fail",
                    {"error": str(exc)[:10000], "only_if_unpublished": True},
                )
            except HTTPError as failure:
                # The claim expired, another worker finished, or the server
                # already has the final publication and can recover its import.
                if failure.code not in (403, 409):
                    raise

        return True


def _file_revision(path: Path):
    status = path.stat()
    return status.st_mtime_ns, status.st_size, status.st_ino


def run_daemon(plugin_id, path, data_dir, stop):
    host_id = host_identifier()
    next_probe = 0.0
    while not stop.is_set():
        try:
            if monotonic() >= next_probe:
                hardware = hardware_inventory()
                next_probe = monotonic() + 300
            profile_revision = _file_revision(path)
            profile = DaemonProfile.load(path, plugin_id)
            revisions = {file: _file_revision(file) for file in (profile.plugins_config, profile.token_file) if file}
            revisions[path] = profile_revision
            _serve_profile(profile, revisions, plugin_id, path, data_dir, stop, host_id, hardware, next_probe)
        except (OSError, ValueError, KeyError) as exc:
            LOGGER.error("Cannot activate %s profile: %s", plugin_id, exc)
            stop.wait(5)


def _serve_profile(profile, revisions, plugin_id, path, data_dir, stop, host_id, hardware, next_probe):
    registry = plugin_registry(plugin_id, profile.plugins_config)
    token = profile.token()
    resources = profile.resources
    if hardware["cpu_count"] and resources.cpu_threads > hardware["cpu_count"]:
        raise ValueError("CPU budget exceeds available CPUs")
    if hardware["memory_total_bytes"] and resources.memory_mb * 1024**2 > hardware["memory_total_bytes"]:
        raise ValueError("RAM budget exceeds physical memory")
    gpu_uuid = None
    if resources.device != "cpu":
        index = int(resources.device.partition(":")[2])
        gpus = hardware["gpus"] or []
        if index >= len(gpus) or (gpus[index]["memory_total_mib"] or 0) < resources.vram_mb:
            raise ValueError("Selected GPU or VRAM budget is unavailable")
        gpu_uuid = gpus[index]["uuid"]
    presence = {
        "host_id": host_id,
        "plugin_id": plugin_id,
        "hostname": socket.gethostname(),
        "hardware": hardware,
        "resources": resources.payload(),
        "capabilities": sorted(registry.operations()),
    }
    lease_request = {
        "host_id": host_id,
        "hostname": presence["hostname"],
        "plugin_id": plugin_id,
        "capabilities": sorted(registry.operations()),
        "lease_seconds": 60,
    }
    command = daemon_command(plugin_id, path, data_dir)

    def announce():
        reply = request_json(profile.server_url, token, {}, "POST", "/api/v1/agent/presence", presence, timeout=8)
        granted = set(reply["capabilities"]).intersection(registry.operations())
        if not granted:
            raise ValueError("The machine credential grants none of this plugin's registered operations")
        return sorted(granted)

    retire = threading.Event()

    def refresh():
        while not retire.wait(30):
            try:
                announce()
            except OSError, ValueError, KeyError:
                LOGGER.warning("Compute presence refresh failed", exc_info=True)

    delay = 5
    registered = False
    thread = threading.Thread(target=refresh, daemon=True, name="compute-presence")
    thread.start()
    try:
        while not stop.is_set():
            if monotonic() >= next_probe or any(
                _file_revision(file) != revision for file, revision in revisions.items()
            ):
                return
            try:
                if not registered:
                    lease_request["capabilities"] = announce()
                    registered = True
                if _poll_once(command, lease_request, token, profile, gpu_uuid, stop):
                    delay = 5
                    continue
                delay = 5
            except OSError, ValueError:
                LOGGER.warning("Compute queue unavailable", exc_info=True)
                registered = False
                delay = min(delay * 2, 60)
            stop.wait(delay)
    finally:
        retire.set()
        thread.join(timeout=9)


def daemon_main(args):
    from kraken_core.process_lifetime import bind_child_process_lifetime

    if args.autostart == "disable":
        set_autostart(args.daemon, args.profile, args.data_dir, enabled=False)
        return 0
    if args.autostart:
        DaemonProfile.load(args.profile, args.daemon)
        set_autostart(args.daemon, args.profile, args.data_dir, enabled=True)
        return 0
    path = args.data_dir / "compute" / args.daemon
    path.mkdir(parents=True, exist_ok=True)
    bind_child_process_lifetime(independent=not args.execute_lease)
    if args.execute_lease:
        try:
            execute_lease(json.load(sys.stdin), args.daemon, path)
        except Exception as exc:
            if not retryable_transport_error(exc):
                raise
            LOGGER.warning("Transport interrupted while executing lease: %s", exc)
            return _RETRY_LEASE
        return 0
    from logging.handlers import RotatingFileHandler

    with host_gate(args.daemon) as acquired:
        if not acquired:
            raise SystemExit(f"A {args.daemon} daemon is already running on this computer")
        handler = RotatingFileHandler(path / "daemon.log", maxBytes=1024**2, backupCount=2, encoding="utf-8")
        LOGGER.addHandler(handler)
        stop = threading.Event()
        try:
            signal.signal(signal.SIGTERM, lambda *_: stop.set())
            run_daemon(args.daemon, args.profile, args.data_dir, stop)
        except KeyboardInterrupt:
            stop.set()
        finally:
            LOGGER.removeHandler(handler)
            handler.close()
    return 0
