"""Repeated frame downloads must not reload an immutable job or its blob row."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import sqlalchemy as sa

from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.workflows import PluginInputV1, PluginJobManifestV1
from kraken_manager.infrastructure.filesystem._codec import encode_model
from kraken_server.agent_auth import AgentIdentity
from kraken_server.agent_gateway import PostgresAgentGateway
from kraken_server.persistent_services_parts.mutate_artifact_series import MutateArtifactSeriesMixin
from kraken_server.services import ValidationError


def test_manifest_reads_immutable_payload_once_per_lease(tmp_path) -> None:
    engine = sa.create_engine("sqlite:///" + str(tmp_path / "server.sqlite3"))
    queue = PostgresAgentGateway(engine, None, None)
    queue.metadata.create_all(engine)
    version_id = str(uuid4())
    manifest = PluginJobManifestV1(
        job_id=str(uuid4()),
        project_id=str(uuid4()),
        layer_id=str(uuid4()),
        target_representation_id=str(uuid4()),
        selection=FrameSelectionV1.rectangle(1, 1, 1, 1),
        actor_principal_id=str(uuid4()),
        capability="frames.vectorize.v1",
        inputs=(PluginInputV1(str(uuid4()), version_id, "a" * 64, "inputs/1.jpg"),),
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
    calls = {"payload": 0}
    original = queue._require_lease

    def counted(connection, job_id, agent, *, lock=True):
        calls["payload"] += 1
        return original(connection, job_id, agent, lock=lock)

    queue._require_lease = counted
    first = queue.manifest(str(manifest.job_id), identity)
    second = queue.manifest(str(manifest.job_id), identity)
    assert str(first.inputs[0].artifact_version_id) == version_id
    assert second == first
    assert calls["payload"] == 1
    with pytest.raises(PermissionError):
        queue.manifest(str(manifest.job_id), AgentIdentity("agent", "test", identity.capabilities, lease_claim="other"))
    engine.dispose()


def test_byte_stream_uses_the_version_blob_already_loaded() -> None:
    seen: list[object] = []

    class Blobs:
        def iter_bytes(self, reference, *, chunk_size=1024 * 1024):
            del chunk_size
            seen.append(reference)
            yield b"jpeg"

    class Factory:
        blobs = Blobs()

    class Service(MutateArtifactSeriesMixin):
        uow_factory = Factory()

        def get_artifact_version(self, project_id, version_id):
            del project_id, version_id
            return {"blob": {"sha256": "ab" * 32, "size_bytes": 4}}

        @property
        def projections(self):
            raise AssertionError("blob bytes must not load the artifact row again")

    assert b"".join(Service().iter_artifact_bytes("project", str(uuid4()))) == b"jpeg"
    assert seen[0].sha256 == "ab" * 32
    assert seen[0].size_bytes == 4


def test_byte_stream_rejects_an_external_version() -> None:
    class Service(MutateArtifactSeriesMixin):
        def get_artifact_version(self, project_id, version_id):
            del project_id, version_id
            return {"filename": "remote.jpg"}

    with pytest.raises(ValidationError):
        Service().iter_artifact_bytes("project", str(uuid4()))
