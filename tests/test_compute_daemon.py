"""Machine daemon contracts and its actual headless process boundary."""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
import subprocess
import sys
import threading
import time
from urllib.parse import unquote
from uuid import uuid4

import pytest

from kraken_agent.compute_daemon import DaemonProfile, host_gate, host_identifier
from kraken_agent.compute_resources import ComputeResources


@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 3},
        {"cpu_threads": True},
        {"memory_mb": 0},
        {"device": "cuda:0"},
        {"vram_mb": 512},
        {"device": "cuda:0", "vram_mb": 512},
    ],
)
def test_invalid_contour_profile_limits(changes):
    payload = dict(cpu_threads=2, workers=1, device="cpu", vram_mb=0, memory_mb=1024)
    with pytest.raises(ValueError):
        ComputeResources.parse(payload | changes, "contour")


def test_relative_token_path_and_distinct_gpu_budget(tmp_path):
    (tmp_path / "token").write_text("test-machine")
    path = tmp_path / "neural.json"
    path.write_text(
        json.dumps(
            {
                "server_url": "https://kraken.test",
                "token_file": "token",
                "resources": dict(cpu_threads=4, workers=1, memory_mb=2048, device="cuda:2", vram_mb=512),
            }
        )
    )
    profile = DaemonProfile.load(path, "neuralimage")
    assert profile.token() == "test-machine"
    assert profile.resources.environment()["CUDA_VISIBLE_DEVICES"] == "2"
    assert profile.resources.environment()["KRAKEN_COMPUTE_VRAM_MB"] == "512"


def test_machine_gate_excludes_another_process_then_releases():
    key = str(uuid4())
    script = """
import sys
from kraken_agent.compute_daemon import host_gate
with host_gate(sys.argv[1]) as acquired:
    print(int(acquired))
"""

    def contender():
        return subprocess.check_output([sys.executable, "-c", script, key], text=True).strip()

    with host_gate(key) as acquired:
        assert acquired
        assert contender() == "0"
    assert contender() == "1"


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object accounting")
def test_executor_bounds_memory_and_cpu_of_real_child():
    script = """
import subprocess, sys
from kraken_agent.compute_resources import ComputeResources, apply_executor_limits
apply_executor_limits(ComputeResources(1, 1, 160, "cpu", 0))
code = '''import psutil
assert len(psutil.Process().cpu_affinity()) == 1
try:
    bytearray(240*1024**2)
except MemoryError:
    print("bounded")
'''
subprocess.run([sys.executable, "-c", code], check=True)
"""
    assert subprocess.check_output([sys.executable, "-c", script], text=True).strip() == "bounded"


@contextmanager
def protocol_server():
    events = queue.Queue()
    completed = threading.Event()
    offered = threading.Event()
    job_id = str(uuid4())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            events.put(
                (
                    self.path, payload, self.headers.get("Authorization"), self.headers.get("X-Kraken-Lease-Claim"),
                    self.headers.get("X-Kraken-Host"), self.headers.get("X-Kraken-Plugin"),
                )
            )
            response = {"capabilities": ["frames.vectorize.v1"]} if self.path.endswith("/presence") else {}
            if self.path.endswith("/lease"):
                if not offered.is_set():
                    response["job"] = {"job_id": job_id, "lease_claim": "test-claim", "result_ready": True}
                    offered.set()
                else:
                    response["job"] = None
            if self.path.endswith("/complete"):
                completed.set()
            encoded = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", events, completed
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_daemon_registers_then_resumes_real_executor_over_http(tmp_path):
    with protocol_server() as (url, events, completed):
        filename = tmp_path / "contour.json"
        filename.write_text(
            json.dumps(
                {
                    "server_url": url,
                    "resources": dict(cpu_threads=1, workers=1, memory_mb=1024, device="cpu", vram_mb=0),
                }
            )
        )
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "kraken_agent",
                "--daemon",
                "contour",
                "--profile",
                str(filename),
                "--data-dir",
                str(tmp_path),
            ],
            env=os.environ | {"KRAKEN_AGENT_TOKEN": "test-machine"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 20
            while not completed.wait(0.2) and time.monotonic() < deadline:
                if process.poll() is not None:
                    break
            if not completed.is_set():
                process.kill()
                pytest.fail(f"executor failed: {process.communicate(timeout=5)!r}; events={list(events.queue)!r}")
            messages = list(events.queue)
            assert all(item[2] == "Bearer test-machine" for item in messages)
            presence, lease = messages[:2]
            assert presence[0] == "/api/v1/agent/presence"
            assert presence[1]["plugin_id"] == "contour"
            assert presence[1]["resources"]["memory_mb"] == 1024
            assert presence[1]["hardware"]["cpu_count"] >= 1
            assert lease[1]["host_id"] == presence[1]["host_id"] == host_identifier()
            assert lease[1]["hostname"] == presence[1]["hostname"]
            assert lease[1]["capabilities"] == ["frames.vectorize.v1"]
            complete = next(item for item in messages if item[0].endswith("/complete"))
            assert complete[3] == "test-claim"
            assert unquote(complete[4]) == presence[1]["hostname"]
            assert complete[5] == "contour"
        finally:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=10)


def test_changed_profile_applies_after_active_batch(tmp_path, monkeypatch):
    from kraken_agent import compute_daemon as daemon

    path = tmp_path / "profile.json"

    def write_profile(memory):
        path.write_text(
            json.dumps(
                {
                    "server_url": "http://127.0.0.1:8000",
                    "resources": {
                        "cpu_threads": 1,
                        "workers": 1,
                        "memory_mb": memory,
                        "device": "cpu",
                        "vram_mb": 0,
                    },
                }
            )
        )

    write_profile(256)
    monkeypatch.setenv("KRAKEN_AGENT_TOKEN", "test-machine")
    monkeypatch.setattr(
        daemon, "hardware_inventory", lambda: {"cpu_count": 1, "memory_total_bytes": 2**30, "gpus": None}
    )
    ready = threading.Event()
    release = threading.Event()
    stop = threading.Event()
    observed = []
    tasks = []

    def request(_url, _token, _headers, _method, endpoint, payload, **_kwargs):
        if endpoint.endswith("/presence"):
            observed.append(payload["resources"]["memory_mb"])
            return {"capabilities": ["frames.binary-segment.v2"]}
        assert payload["capabilities"] == ["frames.binary-segment.v2"]
        return {"job": {"job_id": "test-job", "lease_claim": "test-claim"}}

    def executor(_command, _message, resources, _stop):
        tasks.append(resources.memory_mb)
        if len(tasks) == 1:
            ready.set()
            assert release.wait(5)
        else:
            stop.set()

    monkeypatch.setattr(daemon, "request_json", request)
    monkeypatch.setattr(daemon, "_run_executor", executor)
    thread = threading.Thread(target=daemon.run_daemon, args=("neuralimage", path, tmp_path, stop))
    thread.start()
    try:
        assert ready.wait(5)
        write_profile(512)
        assert observed == [256] and tasks == [256]
    finally:
        release.set()
        thread.join(5)
        stop.set()
    assert not thread.is_alive()
    assert observed == tasks == [256, 512]


def test_contour_daemon_two_processes_publish_same_order_and_cif(tmp_path, monkeypatch):
    from dataclasses import replace
    import hashlib
    from io import BytesIO
    from PIL import Image
    from contour.worker import run
    from tests.test_plugin_app_v1_bridges import _manifest

    images = []
    for shade in (30, 145, 245):
        stream = BytesIO()
        Image.new("L", (48, 48), shade).save(stream, format="PNG")
        images.append(stream.getvalue())
    manifest = _manifest(operation="frames.vectorize.v1", payload=images[0])
    frames = tuple(
        replace(
            manifest.inputs[0],
            frame_id=f"frame-{i}",
            artifact_version_id=f"version-{i}",
            x=i,
            relative_path=f"inputs/{i}.png",
            sha256=hashlib.sha256(data).hexdigest(),
        )
        for i, data in enumerate(images, start=1)
    )
    manifest = replace(manifest, inputs=frames)
    observed = []
    for count in (1, 2):
        base = tmp_path / str(count)
        (base / "inputs").mkdir(parents=True)
        for item, data in zip(frames, images, strict=True):
            (base / item.relative_path).write_bytes(data)
        job = base / "job.json"
        job.write_text(manifest.to_json(), encoding="utf-8")
        monkeypatch.setenv("KRAKEN_COMPUTE_WORKERS", str(count))
        monkeypatch.setenv("OMP_NUM_THREADS", "1")
        result = run(job, base / "result.json", base)
        assert result.outcome == "succeeded"
        assert [out.frame_id for out in result.outputs] == [f.frame_id for f in frames]
        observed.append([out.sha256 for out in result.outputs])
    assert observed[0] == observed[1]


def test_missing_headless_plugin_command_is_rejected_before_presence(tmp_path):
    from kraken_agent.compute_daemon import plugin_registry

    registry = tmp_path / "plugins.json"
    registry.write_text(
        json.dumps(
            {
                "plugins": [
                    {
                        "operation": "frames.vectorize.v1",
                        "command": [str(tmp_path / "missing-contour.exe")],
                        "modes": ["headless"],
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="executable.*unavailable"):
        plugin_registry("contour", registry)


def test_contour_headless_daemon_advertises_dataset_prepare(tmp_path):
    """Contour's headless worker builds training datasets, so the compute daemon
    must be allowed to advertise ``frames.dataset.prepare.v1``. Without it the
    operation is never schedulable headless even though the worker, the server
    submission handler and the machine token all support it."""
    from kraken_agent.compute_daemon import plugin_registry
    from kraken_core.compute_resources import PLUGIN_OPERATIONS

    assert "frames.dataset.prepare.v1" in PLUGIN_OPERATIONS["contour"]

    registry = tmp_path / "plugins.json"
    registry.write_text(
        json.dumps(
            {
                "plugins": [
                    {
                        "operation": "frames.vectorize.v1",
                        "command": [sys.executable, "-c", "pass"],
                        "modes": ["headless"],
                    },
                    {
                        "operation": "frames.dataset.prepare.v1",
                        "command": [sys.executable, "-c", "pass"],
                        "modes": ["headless"],
                    },
                ]
            }
        )
    )
    operations = plugin_registry("contour", registry).operations()
    assert operations == frozenset({"frames.vectorize.v1", "frames.dataset.prepare.v1"})


@pytest.mark.skipif(os.name != "nt", reason="Windows sign-in startup")
def test_autostart_profiles_enable_and_disable_independently(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import winreg
    from kraken_agent.compute_daemon import set_autostart

    values = {}
    opened = []

    def open_key(parent, name, *, access):
        opened.append((parent, name, access))
        return nullcontext("test-run-key")

    def store(key, name, reserved, kind, value):
        assert key == "test-run-key" and reserved == 0 and kind == winreg.REG_SZ
        values[name] = value

    def remove(key, name):
        assert key == "test-run-key"
        if name not in values:
            raise FileNotFoundError(name)
        del values[name]

    monkeypatch.setattr(winreg, "CreateKeyEx", open_key)
    monkeypatch.setattr(winreg, "SetValueEx", store)
    monkeypatch.setattr(winreg, "DeleteValue", remove)
    # Keep startup strings under the Windows Run key limit, including on
    # runners whose pytest temp prefix is unusually long.
    from pathlib import Path

    root = Path("C:/Kraken test")
    for plugin in ("contour", "neuralimage"):
        set_autostart(plugin, root / (plugin + ".json"), root, enabled=True)
        assert "--daemon " + plugin in values["KrakenCompute-" + plugin]
        assert '"' + str(root / (plugin + ".json")) + '"' in values["KrakenCompute-" + plugin]
    set_autostart("contour", root / "contour.json", root, enabled=False)
    set_autostart("contour", root / "contour.json", root, enabled=False)
    assert set(values) == {"KrakenCompute-neuralimage"}
    assert all(
        parent == winreg.HKEY_CURRENT_USER
        and name == r"Software\Microsoft\Windows\CurrentVersion\Run"
        and access == winreg.KEY_SET_VALUE
        for parent, name, access in opened
    )


@pytest.mark.parametrize("exitcode,expected_report", [(42, True), (75, False), (0, False)])
def test_actual_executor_exit_reports_only_unexpected_failures(tmp_path, monkeypatch, exitcode, expected_report):
    from kraken_agent import compute_daemon as daemon

    profile = DaemonProfile("http://127.0.0.1", ComputeResources(1, 1, 1024, "cpu", 0), None, None)
    lease = {"job_id": "identity", "lease_claim": "claim"}
    calls = []

    def request(_url, _token, headers, _method, endpoint, payload, **_kwargs):
        calls.append((endpoint, headers, payload))
        return {"job": lease}

    monkeypatch.setattr(daemon, "request_json", request)
    command = [sys.executable, "-c", f"import sys; sys.stdin.buffer.read(); sys.exit({exitcode})"]
    assert daemon._poll_once(command, {"host_id": "host"}, "test", profile, None, threading.Event())
    assert len(calls) == 1 + int(expected_report)
    if expected_report:
        endpoint, headers, payload = calls[-1]
        assert endpoint.endswith("/identity/fail")
        assert headers == {"X-Kraken-Lease-Claim": "claim"}
        assert payload == {"error": "Lease executor exited with code 42", "only_if_unpublished": True}


@pytest.mark.parametrize("status", [403, 409])
def test_executor_crash_cannot_override_lost_claim_or_final_publication(monkeypatch, status):
    from kraken_agent import compute_daemon as daemon
    from urllib.error import HTTPError

    profile = DaemonProfile("http://127.0.0.1", ComputeResources(1, 1, 1024, "cpu", 0), None, None)

    def request(_url, _token, _headers, _method, endpoint, payload, **_kwargs):
        if endpoint.endswith("/lease"):
            return {"job": {"job_id": "id", "lease_claim": "claim"}}
        assert payload["only_if_unpublished"]
        raise HTTPError(endpoint, status, "already settled", None, None)

    def crash(*_):
        raise ChildProcessError("out of memory")

    monkeypatch.setattr(daemon, "request_json", request)
    monkeypatch.setattr(daemon, "_run_executor", crash)
    assert daemon._poll_once([], {"host_id": "host"}, "token", profile, None, threading.Event())


@pytest.mark.skipif(os.name != "nt", reason="Windows ProcessPoolExecutor worker limit")
def test_large_windows_host_limit_checked_before_any_cpu_reservation(tmp_path):
    file = tmp_path / "profile.json"

    def write(workers):
        file.write_text(
            json.dumps(
                {
                    "server_url": "http://localhost",
                    "resources": dict(cpu_threads=128, memory_mb=4096, workers=workers, device="cpu", vram_mb=0),
                }
            )
        )

    write(61)
    assert DaemonProfile.load(file, "contour").resources.workers == 61
    write(62)
    with pytest.raises(ValueError, match="61"):
        DaemonProfile.load(file, "contour")
