"""Queue scheduling through authenticated compute profiles."""

from datetime import UTC, datetime, timedelta
from dataclasses import replace
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa

from kraken_server.agent_auth import AgentIdentity
from kraken_server.agent_gateway import PostgresAgentGateway
from kraken_server.app import create_app

pytest_plugins = ["tests.test_admin_project_workflows"]

CONTOUR = "frames.vectorize.v1"
NEURAL = "frames.binary-segment.v2"
AGENT = AgentIdentity("machine", "Test agent", frozenset({CONTOUR, NEURAL}))


@pytest.fixture
def queue(tmp_path):
    engine = sa.create_engine("sqlite:///" + str(tmp_path / "pool.db"))
    gateway = PostgresAgentGateway(engine, None, None)
    gateway.metadata.create_all(engine)
    yield gateway
    engine.dispose()


def presence(host_id, plugin_id, **overrides):
    return dict(
        {
            "host_id": host_id,
            "hostname": host_id,
            "plugin_id": plugin_id,
            "hardware": {"cpu_name": "Test processor", "cpu_count": 4, "memory_total_bytes": 2**33, "gpus": []},
            "resources": {"cpu_threads": 2, "workers": 1, "memory_mb": 256, "device": "cpu", "vram_mb": 0},
        },
        **overrides,
    )


def test_selected_hosts_and_cross_plugin_occupancy_survive_gateway_restart(queue):
    for host_id, plugin_id in (("fast", "contour"), ("slow", "contour"), ("fast", "neuralimage")):
        queue.record_presence(replace(AGENT, token_id=host_id), presence(host_id, plugin_id))

    def submit(capability, allowed):
        job_id = str(uuid4())
        queue._submit_payload(
            job_id, str(uuid4()), dict(capability=capability, parameters={"compute_host_ids": allowed})
        )
        return job_id

    first = submit(CONTOUR, ["fast"])
    second = submit(NEURAL, ["fast"])
    assert queue.lease(AGENT, job_id=first) is None
    assert queue.lease(replace(AGENT, token_id="slow"), host_id="slow", plugin_id="contour") is None
    fast = replace(AGENT, token_id="fast")
    assert queue.lease(fast, host_id="fast", plugin_id="contour")["job_id"] == first
    reopened = PostgresAgentGateway(queue.engine, None, None)
    assert reopened.lease(fast, host_id="fast", plugin_id="neuralimage") is None
    assert {entry["state"] for entry in reopened.compute_hosts() if entry["host_id"] == "fast"} == {"busy"}
    reopened.cancel(first)
    assert reopened.lease(fast, host_id="fast", plugin_id="neuralimage")["job_id"] == second


def test_stale_or_unregistered_profile_cannot_take_work_and_token_is_bound(queue):
    queue.record_presence(AGENT, presence("pc", "contour"))
    alien = AgentIdentity("other", "another", AGENT.capabilities)
    with pytest.raises(PermissionError):
        queue.record_presence(alien, presence("pc", "contour"))
    with pytest.raises(PermissionError):
        queue.record_presence(AGENT, presence("wrong", "contour"))
    with pytest.raises(PermissionError):
        queue.lease(alien, host_id="pc", plugin_id="contour")
    with queue.engine.begin() as connection:
        connection.execute(queue.profiles.update().values(last_seen=datetime.now(UTC) - timedelta(hours=1)))
    assert queue.compute_hosts()[0]["state"] == "offline"
    assert queue.lease(AGENT, host_id="pc", plugin_id="contour") is None


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_expired_unpublished_compute_attempt_releases_output_ids_but_retains_checkpoint(
    queue, tmp_path, backend, request
):
    from hashlib import sha256
    from kraken_manager.infrastructure.blob.filesystem import FilesystemBlobStore
    from tests.test_agent_queue_admission import manifest

    if backend == "postgres":
        queue = PostgresAgentGateway(request.getfixturevalue("database")[0].engine, None, None)
    queue.blobs = FilesystemBlobStore(tmp_path / "storage")
    job = manifest(parameters={"compute_host_ids": ["a", "b"], "execution_mode": "headless"})
    queue.submit(job)
    agents = {host: replace(AGENT, token_id=host) for host in ("a", "b")}
    for host, identity in agents.items():
        queue.record_presence(identity, presence(host, "contour"))
    first = queue.lease(agents["a"], host_id="a", plugin_id="contour")
    original = replace(agents["a"], lease_claim=first["lease_claim"])

    def upload(actor, name, data):
        return queue.upload_output(job.job_id, name, actor, [data], expected_sha256=sha256(data).hexdigest())

    upload(original, "mask", b"old")
    digest = sha256(b"checkpoint").hexdigest()
    upload(original, "checkpoint-" + digest, b"checkpoint")
    snapshot = {
        "checkpoint": {"files": [{"relative_path": "checkpoints/progress", "size_bytes": 10, "sha256": digest}]}
    }
    queue.save_execution_state(job.job_id, original, snapshot)
    with queue.engine.begin() as connection:
        connection.execute(
            queue.jobs.update()
            .where(queue.jobs.c.job_id == job.job_id)
            .values(lease_until=datetime.now(UTC) - timedelta(seconds=1))
        )
    reclaimed = queue.lease(agents["b"], host_id="b", plugin_id="contour")
    assert not reclaimed["result_ready"]
    current = replace(agents["b"], lease_claim=reclaimed["lease_claim"])
    with pytest.raises(PermissionError):
        upload(original, "mask", b"late")
    upload(current, "mask", b"new")
    assert queue.output_blob(job.job_id, "mask").sha256 == sha256(b"new").hexdigest()
    queue.save_execution_state(job.job_id, current, snapshot)
    assert queue.checkpoint_blob(job.job_id, digest, current).size_bytes == 10


def test_authenticated_presence_and_machine_list(queue, caplog, monkeypatch):
    monkeypatch.setenv("KRAKEN_LOG_LEVEL", "low")
    class Tokens:
        def resolve(self, token):
            return AGENT if token == "kat_test" else None

    app = create_app(development=True, agent_gateway=queue, agent_token_store=Tokens())
    with TestClient(app, client=("192.0.2.17", 54321)) as client:
        url = "/api/v1/agent/presence"
        headers = {"Authorization": "Bearer kat_test"}
        assert client.post(url, json=presence("pc", "contour")).status_code == 401
        assert client.post(url, headers=headers, json=presence("pc", "contour", resources={})).status_code == 422
        assert (
            client.post(
                url, headers=headers, json=presence("pc", "neuralimage", hardware={"cpu_name": [], "gpus": [3]})
            ).status_code
            == 422
        )
        capabilities = [NEURAL, "dataset.model.train.v1"]
        registration = client.post(url, headers=headers, json=presence("pc", "neuralimage", capabilities=capabilities))
        assert registration.json()["capabilities"] == [NEURAL]
        conflict = client.post(url, headers=headers, json=presence("other-pc", "neuralimage", capabilities=capabilities))
        assert conflict.status_code == 403
        assert "already bound to another computer" in caplog.text
        denial = next(record.getMessage() for record in caplog.records if "already bound" in record.getMessage())
        assert all(value in denial for value in ("Test agent", "other-pc", "192.0.2.17", "NeuralImage", "403"))
        assert "kat_test" not in caplog.text
        assert client.post(
            "/api/v1/agent/lease",
            headers=headers,
            json={
                "host_id": "pc",
                "plugin_id": "neuralimage",
                "capabilities": capabilities,
            },
        ).json() == {"job": None}
        assert client.get("/api/v1/compute/hosts").status_code == 401
        rows = client.get("/api/v1/compute/hosts", headers={"Authorization": "Bearer user"}).json()["hosts"]
        assert [(row["host_id"], row["plugin_id"], row["state"], row["capabilities"]) for row in rows] == [
            ("pc", "neuralimage", "ready", [NEURAL])
        ]
        assert "token_id" not in rows[0]


def test_replacement_machine_token_can_reregister_after_revocation(queue):
    from kraken_server.agent_auth import PostgresAgentTokenStore

    queue.tokens = PostgresAgentTokenStore(queue.engine)
    queue.tokens.metadata.create_all(queue.engine)
    old, _ = queue.tokens.create("pc-old", frozenset({CONTOUR}))
    new, _ = queue.tokens.create("pc-new", frozenset({CONTOUR}))
    queue.record_presence(old, presence("pc", "contour"))
    with pytest.raises(PermissionError):
        queue.record_presence(new, presence("pc", "contour"))
    queue.tokens.revoke(old.token_id)
    assert queue.compute_hosts()[0]["state"] == "offline"
    assert queue.record_presence(new, presence("pc", "contour")) == [CONTOUR]


@pytest.mark.parametrize("bounded", [False, True])
def test_two_daemons_contending_for_one_host_get_one_lease_and_other_host_can_work(database, bounded):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from kraken_manager.domain.pipeline import PipelineResources
    from kraken_server.agent_resources import QueueResourceBudget

    services = database[0]
    budget = QueueResourceBudget(2, PipelineResources(4, 0, 512)) if bounded else None
    queue = PostgresAgentGateway(services.engine, None, None, resource_budget=budget)
    queue.record_presence(AGENT, presence("a", "contour"))
    queue.record_presence(AGENT, presence("a", "neuralimage"))
    agent_b = replace(AGENT, token_id="second-machine")
    queue.record_presence(agent_b, presence("b", "contour"))
    for capability in (CONTOUR, NEURAL, CONTOUR):
        queue._submit_payload(
            str(uuid4()),
            str(uuid4()),
            {
                "capability": capability,
                "parameters": {"compute_host_ids": ["a", "b"]},
            },
        )

    barrier = Barrier(2)

    def claim(plugin_id):
        barrier.wait(timeout=5)
        return queue.lease(AGENT, host_id="a", plugin_id=plugin_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(claim, ["neuralimage", "contour"]))
    assert sum(result is not None for result in claims) == 1
    assert queue.lease(agent_b, host_id="b", plugin_id="contour")
    status = queue.resource_status()
    assert status["active_leases"] == 2
    assert status["declared_reserved"] == ({"cpu": 4, "gpu": 0, "memory_mb": 512} if bounded else None)
