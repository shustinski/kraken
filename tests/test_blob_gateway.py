from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from kraken_server.app import create_app
from kraken_server.blob_gateway import BlobTicketSigner, validate_public_gateway_url
from kraken_server.services import InMemoryServerServices


class _Gateway:
    def __init__(self) -> None:
        self.signer = BlobTicketSigner("test-secret-which-is-at-least-thirty-two-bytes")
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def ticket(self, operation, digest, size_bytes, *, context=None):
        issued = self.signer.issue(operation, digest, size_bytes, context=context)
        return {
            "mode": "gateway",
            "url": f"http://127.0.0.1:8081/v1/blobs/{digest}",
            "token": issued.token,
            "expires_at": issued.expires_at,
            "sha256": digest,
            "size_bytes": size_bytes,
        }


class _Services(InMemoryServerServices):
    def __init__(self, digest: str) -> None:
        super().__init__()
        self.digest = digest
        self.prepared = None
        self.registered = None

    def prepare_managed_artifact_upload(self, project_id, series_id, payload, context):
        self.prepared = (project_id, series_id, dict(payload), context)
        return None

    def register_managed_artifact_upload(self, project_id, series_id, payload, context):
        self.registered = (project_id, series_id, dict(payload), context)
        return {"artifact_version_id": "version-1", "sha256": self.digest}

    def get_artifact_version(self, project_id, version_id):
        return {
            "project_id": project_id,
            "artifact_version_id": version_id,
            "blob": {"sha256": self.digest, "size_bytes": 12},
        }


def test_ticket_round_trip_rejects_tampering(monkeypatch) -> None:
    monkeypatch.setattr("kraken_server.blob_gateway._unix_time", lambda: 100)
    signer = BlobTicketSigner("test-secret-which-is-at-least-thirty-two-bytes", lifetime_seconds=60)
    ticket = signer.issue("upload", "a" * 64, 123, context={"project": "one"})

    assert ticket.expires_at == 160
    assert signer.verify(ticket.token, operation="upload") == {
        "v": 1,
        "op": "upload",
        "digest": "a" * 64,
        "size": 123,
        "exp": 160,
        "ctx": {"project": "one"},
    }
    with pytest.raises(ValueError, match="Invalid"):
        signer.verify(ticket.token[:-1] + "A", operation="upload")


def test_remote_gateway_accepts_http(monkeypatch) -> None:
    assert validate_public_gateway_url("http://127.0.0.1:8081/") == "http://127.0.0.1:8081"
    assert validate_public_gateway_url("http://192.168.30.12:8081") == "http://192.168.30.12:8081"
    assert validate_public_gateway_url("http://[fd00::12]:8081") == "http://[fd00::12]:8081"
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("10.0.0.8", 0))])
    assert validate_public_gateway_url("http://blob.example.test:8081") == "http://blob.example.test:8081"
    with pytest.raises(ValueError, match="HTTPS"):
        validate_public_gateway_url("http://8.8.8.8:8081")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [
        (2, 1, 6, "", ("10.0.0.8", 0)), (2, 1, 6, "", ("8.8.8.8", 0)),
    ])
    with pytest.raises(ValueError, match="HTTPS"):
        validate_public_gateway_url("http://blob.example.test:8081")
    assert validate_public_gateway_url("https://blob.example.test") == "https://blob.example.test"


@pytest.mark.parametrize("parameters", [{}, {"x": 1, "y": 2, "mapping": "declared"}])
def test_server_issues_and_commits_bound_upload_ticket(parameters) -> None:
    content = b"hello kraken"
    digest = hashlib.sha256(content).hexdigest()
    services = _Services(digest)
    gateway = _Gateway()
    app = create_app(services=services, development=True, blob_gateway=gateway)
    headers = {"Authorization": "Bearer developer", "Idempotency-Key": "upload-1", "If-Match": "0"}
    payload = {
        "filename": "frame.bin",
        "media_type": "application/octet-stream",
        "sha256": digest,
        "size_bytes": len(content),
        "parameters": parameters,
    }

    with TestClient(app) as client:
        initiated = client.post(
            "/api/v1/projects/project-1/artifacts/series-1/uploads",
            headers=headers,
            json=payload,
        )
        assert initiated.status_code == 200
        transfer = initiated.json()
        assert transfer["mode"] == "gateway"
        claims = gateway.signer.verify(transfer["token"], operation="upload")
        assert ("parameters_sha256" in claims["ctx"]) == bool(parameters)
        completed = client.post(
            "/api/v1/projects/project-1/artifacts/series-1/uploads/complete",
            headers=headers,
            json={**payload, "upload_token": transfer["token"]},
        )
        assert completed.status_code == 201
        assert completed.json()["artifact_version_id"] == "version-1"
        assert services.prepared[2].get("parameters", {}) == parameters
        assert services.registered[2].get("parameters", {}) == parameters

        changed_parameters = client.post(
            "/api/v1/projects/project-1/artifacts/series-1/uploads/complete",
            headers=headers,
            json={**payload, "parameters": {"x": 2, "y": 2}, "upload_token": transfer["token"]},
        )
        assert changed_parameters.status_code == 401

        changed = client.post(
            "/api/v1/projects/project-1/artifacts/series-1/uploads/complete",
            headers=headers,
            json={**payload, "filename": "other.bin", "upload_token": transfer["token"]},
        )
        assert changed.status_code == 401

        download = client.get(
            "/api/v1/projects/project-1/artifacts/versions/version-1/download-ticket",
            headers={"Authorization": "Bearer developer"},
        )
        assert download.status_code == 200
        assert gateway.signer.verify(download.json()["token"], operation="download")["digest"] == digest

    assert services.prepared is not None
    assert services.registered is not None
    assert gateway.started is False


@pytest.mark.parametrize("parameters", [None, [], "invalid", {"large": "x" * 65536}])
def test_invalid_gateway_parameters_are_rejected_before_upload_preflight(parameters):
    services, gateway = _Services("a" * 64), _Gateway()
    app = create_app(services=services, development=True, blob_gateway=gateway)
    with TestClient(app) as client:
        response = client.post("/api/v1/projects/project-1/artifacts/series-1/uploads",
            headers={"Authorization": "Bearer developer", "Idempotency-Key": "bad", "If-Match": "0"},
            json=dict(filename="own.bin", media_type="application/octet-stream", sha256="a" * 64,
                      size_bytes=1, parameters=parameters))
        assert response.status_code == 422
        assert services.prepared is None


def test_configuration_protects_gateway_secret(tmp_path: Path) -> None:
    from kraken_server.configuration import ServerConfig, write_config

    executable = tmp_path / "KrakenBlobGateway.exe"
    executable.touch()
    config = write_config(
        tmp_path / "server.toml",
        database_url="postgresql+psycopg://kraken:secret@localhost/kraken",
        blob_root=tmp_path / "blobs",
        source_root=tmp_path / "source",
        derived_root=tmp_path / "derived",
        blob_gateway_public_url="http://127.0.0.1:8081",
        blob_gateway_executable=executable,
    )
    loaded = ServerConfig.load(config.path)

    assert loaded.blob_gateway_secret_value is not None
    assert len(loaded.blob_gateway_secret_value) >= 32
    assert "test-secret" not in config.path.read_text(encoding="utf-8")
    assert loaded.blob_gateway_executable == executable.resolve()


def test_configuration_requires_tls_files_for_https_gateway(tmp_path: Path) -> None:
    from kraken_server.configuration import write_config

    executable = tmp_path / "KrakenBlobGateway.exe"
    executable.touch()

    with pytest.raises(ValueError, match="requires both TLS certificate"):
        write_config(
            tmp_path / "server.toml",
            database_url="postgresql+psycopg://kraken:secret@localhost/kraken",
            blob_root=tmp_path / "blobs",
            source_root=tmp_path / "source",
            derived_root=tmp_path / "derived",
            blob_gateway_public_url="https://files.example.test:8081",
            blob_gateway_executable=executable,
        )


def test_blob_gateway_child_environment_omits_database_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kraken_server.blob_gateway import BlobGatewayManager

    monkeypatch.setenv("KRAKEN_DATABASE_URL", "postgresql+psycopg://kraken:secret@localhost/kraken")
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    manager = BlobGatewayManager(
        public_url="http://127.0.0.1:9",
        bind="127.0.0.1:9",
        blob_root=tmp_path,
        executable=tmp_path / "kraken-blob-gateway.exe",
        secret="integration-secret-which-is-at-least-thirty-two-bytes",
    )

    environment = manager._child_environment()

    assert "KRAKEN_DATABASE_URL" not in environment
    assert environment["KRAKEN_BLOB_GATEWAY_BIND"] == "127.0.0.1:9"
    assert environment["KRAKEN_BLOB_ROOT"] == str(tmp_path.resolve())


def _built_gateway() -> Path:
    explicit = os.environ.get("KRAKEN_BLOB_GATEWAY_TEST_EXE")
    if explicit:
        path = Path(explicit).resolve()
        assert path.is_file(), "Configured Blob Gateway test executable does not exist"
        return path
    root = Path(__file__).parents[1] / "blob_gateway" / "target"
    name = "kraken-blob-gateway.exe" if os.name == "nt" else "kraken-blob-gateway"
    for profile in ("release", "debug"):
        path = root / profile / name
        if path.is_file():
            return path
    pytest.skip("Rust Blob Gateway executable is not built")


def _start_rust_gateway(root: Path, port: int, secret: str) -> subprocess.Popen:
    environment = os.environ.copy()
    environment.update(
        {
            "KRAKEN_BLOB_ROOT": str(root),
            "KRAKEN_BLOB_GATEWAY_BIND": f"127.0.0.1:{port}",
            "KRAKEN_BLOB_GATEWAY_SECRET": secret,
        }
    )
    process = subprocess.Popen(  # noqa: S603 - test launches the repository-built binary
        [str(_built_gateway())],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=0.2) as response:
                if response.status == 200:
                    return process
        except (OSError, urllib.error.URLError):
            time.sleep(0.05)
    process.kill()
    process.wait(timeout=5)
    pytest.fail("Rust Blob Gateway did not become ready")


def _stop_rust_gateway(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def test_rust_gateway_survives_restart_returns_same_bytes(tmp_path: Path) -> None:
    secret = "integration-secret-which-is-at-least-thirty-two-bytes"
    root = tmp_path / "blobs"
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    process = _start_rust_gateway(root, port, secret)
    content = b"restart-stable-bytes"
    digest = hashlib.sha256(content).hexdigest()
    signer = BlobTicketSigner(secret)
    context = {"project": "11111111-1111-1111-1111-111111111111"}
    base_url = f"http://127.0.0.1:{port}"
    try:
        upload = signer.issue("upload", digest, len(content), context=context).token
        request = urllib.request.Request(
            f"{base_url}/v1/blobs/{digest}",
            data=content,
            method="PUT",
            headers={"Authorization": f"Bearer {upload}", "Content-Length": str(len(content))},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.loads(response.read())["sha256"] == digest
    finally:
        _stop_rust_gateway(process)

    process = _start_rust_gateway(root, port, secret)
    try:
        download = signer.issue("download", digest, len(content), context=context).token
        request = urllib.request.Request(
            f"{base_url}/v1/blobs/{digest}",
            headers={"Authorization": f"Bearer {download}"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.read() == content
        head = urllib.request.Request(
            f"{base_url}/v1/blobs/{digest}",
            method="HEAD",
            headers={"Authorization": f"Bearer {signer.issue('download', digest, len(content), context=context).token}"},
        )
        with urllib.request.urlopen(head, timeout=5) as response:
            assert response.status == 200
            assert digest in response.headers["ETag"]
            assert response.headers["Content-Length"] == str(len(content))
        with pytest.raises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(urllib.request.Request(f"{base_url}/v1/blobs/{digest}"), timeout=5)
        assert denied.value.code == 401
    finally:
        _stop_rust_gateway(process)


def test_rust_gateway_streams_python_signed_upload_and_range_download(tmp_path: Path) -> None:
    executable = _built_gateway()
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    secret = "integration-secret-which-is-at-least-thirty-two-bytes"
    environment = os.environ.copy()
    environment.update(
        {
            "KRAKEN_BLOB_ROOT": str(tmp_path / "blobs"),
            "KRAKEN_BLOB_GATEWAY_BIND": f"127.0.0.1:{port}",
            "KRAKEN_BLOB_GATEWAY_SECRET": secret,
        }
    )
    process = subprocess.Popen(  # noqa: S603 - test launches the repository-built binary
        [str(executable)],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=0.2) as response:
                    if response.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                time.sleep(0.05)
        else:
            pytest.fail("Rust Blob Gateway did not become ready")

        content = (b"Kraken direct data plane\n" * 1024) + b"end"
        digest = hashlib.sha256(content).hexdigest()
        signer = BlobTicketSigner(secret)
        context = {"project": "11111111-1111-1111-1111-111111111111"}
        upload = signer.issue("upload", digest, len(content), context=context).token
        request = urllib.request.Request(
            f"{base_url}/v1/blobs/{digest}",
            data=content,
            method="PUT",
            headers={"Authorization": f"Bearer {upload}", "Content-Length": str(len(content))},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.loads(response.read())
        assert result == {"sha256": digest, "size_bytes": len(content), "already_existed": False}
        assert (tmp_path / "blobs" / digest[:2] / digest[2:4] / digest).read_bytes() == content

        download = signer.issue("download", digest, len(content), context=context).token
        request = urllib.request.Request(
            f"{base_url}/v1/blobs/{digest}",
            headers={"Authorization": f"Bearer {download}", "Range": "bytes=7-19"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == f"bytes 7-19/{len(content)}"
            assert response.read() == content[7:20]
        # Successful deduplication verifies existing bytes as well as size.
        repeated = urllib.request.Request(f"{base_url}/v1/blobs/{digest}", data=content, method="PUT",
            headers={"Authorization": f"Bearer {upload}", "Content-Length": str(len(content))})
        with urllib.request.urlopen(repeated, timeout=5) as response:
            assert json.loads(response.read())["already_existed"] is True
        target = tmp_path / "blobs" / digest[:2] / digest[2:4] / digest
        target.write_bytes(b"x" * len(content))
        with pytest.raises(urllib.error.HTTPError) as corrupted:
            urllib.request.urlopen(repeated, timeout=5)
        assert corrupted.value.code == 409
        assert target.read_bytes() == b"x" * len(content)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def test_blob_benchmark_runs_parallel_streams(tmp_path: Path) -> None:
    executable = _built_gateway()
    from kraken_server.blob_benchmark import run_blob_benchmark
    from kraken_server.configuration import write_config

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    config = write_config(
        tmp_path / "server.toml",
        database_url="postgresql+psycopg://unused:unused@localhost/unused",
        blob_root=tmp_path / "blobs",
        source_root=tmp_path / "source",
        derived_root=tmp_path / "derived",
        blob_gateway_public_url=f"http://127.0.0.1:{port}",
        blob_gateway_bind=f"127.0.0.1:{port}",
        blob_gateway_executable=executable,
    )

    result = run_blob_benchmark(config.path, clients=4, size_mib=2)

    assert result.clients == 4
    assert result.total_bytes == 8 * 1024 * 1024
    assert result.gigabits_per_second > 0
