"""Contour results are uploaded as batches, not one ticket per frame."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa
import urllib.error
import urllib.request

from kraken_agent.runner import PluginRegistry
from kraken_agent.server_worker import ServerAgentWorker
from kraken_manager.domain.artifacts import BlobRef
from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.workflows import PluginInputV1, PluginJobManifestV1
from kraken_manager.infrastructure.filesystem._codec import encode_model
from kraken_server.agent_auth import AgentIdentity
from kraken_server.agent_gateway import PostgresAgentGateway
from kraken_server.interface.http.routes.agent import output_batch_items
from kraken_server.operation_log import Requester, describe_request
from kraken_server.services import ValidationError


def _identity_of(payload: dict) -> tuple[str, int]:
    digest = str(payload.get("sha256", "")).lower()
    if len(digest) != 64:
        raise ValidationError("A valid SHA-256 digest is required")
    return digest, int(payload["size_bytes"])


def test_output_batch_rejects_an_empty_or_repeated_list() -> None:
    with pytest.raises(ValidationError):
        output_batch_items({"items": []}, _identity_of)
    with pytest.raises(ValidationError):
        output_batch_items(
            {
                "items": [
                    {"output_id": "same", "sha256": "a" * 64, "size_bytes": 1},
                    {"output_id": "same", "sha256": "b" * 64, "size_bytes": 1},
                ]
            },
            _identity_of,
        )


def test_batch_journal_is_one_line_for_the_whole_packet() -> None:
    job_id = "73c81c4a-0d41-4a4e-8262-7b75805a3a20"
    message = describe_request(
        "POST",
        f"/api/v1/agent/jobs/{job_id}/output-upload-batches",
        200,
        route="/api/v1/agent/jobs/{job_id}/output-upload-batches",
        params={"job_id": job_id},
        requester=Requester(agent_name="Mark"),
    )
    assert message == (
        "агент «Mark» — запрашивает пакет ссылок для выгрузки результатов: "
        f"задача «{job_id[:8]}» → 200"
    )


def _leased_queue(tmp_path):
    engine = sa.create_engine("sqlite:///" + str(tmp_path / "server.sqlite3"))
    queue = PostgresAgentGateway(engine, None, None)
    queue.metadata.create_all(engine)
    manifest = PluginJobManifestV1(
        job_id=str(uuid4()),
        project_id=str(uuid4()),
        layer_id=str(uuid4()),
        target_representation_id=str(uuid4()),
        selection=FrameSelectionV1.rectangle(1, 1, 1, 1),
        actor_principal_id=str(uuid4()),
        capability="frames.vectorize.v1",
        inputs=(PluginInputV1(str(uuid4()), str(uuid4()), "a" * 64, "inputs/1.jpg"),),
        parameters={},
    )
    now = datetime.now(UTC)
    with engine.begin() as connection:
        connection.execute(
            sa.insert(queue.jobs).values(
                job_id=str(manifest.job_id),
                project_id=str(manifest.project_id),
                state="leased",
                payload=encode_model(manifest),
                lease_owner="agent",
                lease_claim="claim",
                lease_until=now + timedelta(minutes=5),
                lease_attempts=1,
                created_at=now,
                updated_at=now,
            )
        )
    identity = AgentIdentity("agent", "test", frozenset({"frames.vectorize.v1"}), lease_claim="claim")
    stored: dict[str, BlobRef] = {}

    class Blobs:
        def stat(self, reference: BlobRef) -> BlobRef:
            found = stored[reference.sha256]
            if found.size_bytes != reference.size_bytes:
                raise RuntimeError("missing")
            return found

    queue.blobs = Blobs()
    return queue, identity, str(manifest.job_id), stored, engine


def test_register_outputs_checks_the_lease_once_for_the_batch(tmp_path) -> None:
    queue, identity, job_id, stored, engine = _leased_queue(tmp_path)
    queue.manifest(job_id, identity)
    calls = {"lease": 0}
    original = queue._require_lease

    def counted(connection, leased_job, agent, *, lock=True):
        calls["lease"] += 1
        return original(connection, leased_job, agent, lock=lock)

    queue._require_lease = counted
    first = BlobRef("a" * 64, 3)
    second = BlobRef("b" * 64, 4)
    stored[first.sha256] = first
    stored[second.sha256] = second
    registered = queue.register_outputs(job_id, identity, [("one", first.sha256, 3), ("two", second.sha256, 4)])
    assert registered == {"registered": 2}
    assert calls["lease"] == 1
    assert queue.register_outputs(job_id, identity, [("one", first.sha256, 3)]) == {"registered": 1}
    with pytest.raises(RuntimeError, match="different content"):
        queue.register_outputs(job_id, identity, [("one", second.sha256, 4)])
    engine.dispose()


def test_worker_requests_one_ticket_batch_and_uploads_frames_together(tmp_path, monkeypatch) -> None:
    import kraken_agent.server_worker as worker_module

    monkeypatch.setattr(worker_module, "_OUTPUT_UPLOAD_BATCH", 2)
    worker = ServerAgentWorker(
        server_url="http://127.0.0.1:9",
        token="token",
        data_dir=tmp_path,
        registry=PluginRegistry(),
    )
    root = tmp_path / "stage"
    root.mkdir()
    outputs = []
    for index in range(3):
        path = root / f"{index}.cif"
        path.write_bytes(f"cif-{index}".encode())
        outputs.append(SimpleNamespace(output_id=f"out-{index}", sha256=f"{index}" * 64, relative_path=f"{index}.cif"))
    calls: list[tuple[str, dict | None]] = []

    def request(method, path, payload=None, timeout=30):
        del method, timeout
        calls.append((path, payload))
        if path.endswith("/output-upload-batches"):
            return {
                "mode": "gateway",
                "items": [
                    {
                        "output_id": item["output_id"],
                        "url": f"http://127.0.0.1:8081/v1/blobs/{item['sha256']}",
                        "token": f"ticket-{item['output_id']}",
                        "sha256": item["sha256"],
                        "size_bytes": item["size_bytes"],
                    }
                    for item in payload["items"]
                ],
            }
        assert path.endswith("/output-upload-batches/complete")
        return {"registered": len(payload["items"])}

    puts: list[str] = []
    progress = []
    worker.progress = lambda done, total, label: progress.append((done, total, label))

    def urlopen(upload, timeout=120):
        del timeout
        puts.append(upload.get_header("Authorization"))
        upload.data.read()

        class Response:
            def read(self):
                return b""

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    worker._request = request
    worker._publish_plugin_outputs("job", SimpleNamespace(path=root), outputs)
    ticket_calls = [payload for path, payload in calls if path.endswith("/output-upload-batches")]
    complete_calls = [payload for path, payload in calls if path.endswith("/complete")]
    assert [len(payload["items"]) for payload in ticket_calls] == [2, 1]
    assert [len(payload["items"]) for payload in complete_calls] == [2, 1]
    assert sorted(puts) == ["Bearer ticket-out-0", "Bearer ticket-out-1", "Bearer ticket-out-2"]
    assert [(done, total) for done, total, _ in progress] == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_worker_keeps_single_uploads_when_the_server_has_no_batch_route(tmp_path) -> None:
    worker = ServerAgentWorker(
        server_url="http://127.0.0.1:9",
        token="token",
        data_dir=tmp_path,
        registry=PluginRegistry(),
    )
    root = tmp_path / "stage"
    root.mkdir()
    path = root / "0.cif"
    path.write_bytes(b"cif")
    output = SimpleNamespace(output_id="out-0", sha256="c" * 64, relative_path="0.cif")

    def request(method, route, payload=None, timeout=30):
        del method, payload, timeout
        raise urllib.error.HTTPError(route, 404, "missing", hdrs=None, fp=None)

    uploaded: list[str] = []
    worker._request = request
    worker._upload = lambda upload_path, source, staging_root=None: uploaded.append(upload_path)
    worker._publish_plugin_outputs("job", SimpleNamespace(path=root), [output])
    assert len(uploaded) == 1
    assert uploaded[0].startswith("/api/v1/agent/jobs/job/outputs/out-0?")


def test_worker_uses_proxy_negotiated_for_entire_batch(tmp_path, monkeypatch):
    from io import BytesIO

    worker = ServerAgentWorker(server_url="http://127.0.0.1:9", token="test", data_dir=tmp_path,
                               registry=PluginRegistry())
    (tmp_path / "0.cif").write_bytes(b"result")
    requests = []
    def negotiate(method, path, payload):
        requests.append(path)
        return {"mode": "proxy"}

    worker._request = negotiate
    posts = []
    def upload(request, *, timeout):
        posts.append((request.get_method(), request.data.read()))
        return BytesIO(b"{}")

    monkeypatch.setattr(urllib.request, "urlopen", upload)
    output = SimpleNamespace(output_id="out", sha256="a" * 64, relative_path="0.cif")
    worker._publish_plugin_outputs("job", SimpleNamespace(path=tmp_path), [output])
    assert requests == ["/api/v1/agent/jobs/job/output-upload-batches"]
    assert posts == [("POST", b"result")]
