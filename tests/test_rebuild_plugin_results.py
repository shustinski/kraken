from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest


@pytest.fixture
def imported():
    job = SimpleNamespace(
        id=str(uuid4()), project_id=str(uuid4()), layer_id=str(uuid4()), capability="frames.binary-segment.v2"
    )
    version_id = str(uuid4())
    data = b"binary image"
    digest = sha256(data).hexdigest()
    output = dict(
        output_id=version_id,
        frame_id=str(uuid4()),
        outcome="succeeded",
        relative_path="outputs/frame.png",
        sha256=digest,
        media_type="image/png",
        role="binary-image",
    )
    event = SimpleNamespace(
        payload={
            "artifact_version_ids": [version_id],
            "result": {
                "job_id": job.id,
                "plugin_name": "NeuralImage",
                "plugin_version": "1",
                "results": [output],
                "parameters_applied": {},
                "outcome": "succeeded",
            },
        }
    )
    service = Mock()
    service.projections.list_plugin_jobs.return_value = [job]
    service.projections.list_layers.return_value = [
        SimpleNamespace(id=job.layer_id, name="M1", project_id=job.project_id)
    ]
    service.events.load_stream.side_effect = lambda stream, **_: (event,) if stream.startswith("plugin-job:") else ()
    service.uow_factory.blobs.iter_bytes.return_value = (data,)
    return service, job, event, data


def test_rebuild_reads_approved_blobs_without_rerunning_job(imported, monkeypatch):
    from kraken_server import rebuild_plugin_results as rebuild

    service, job, _, data = imported

    def publish(files, *, job, layer_name, reader, manifest, **_kw):
        assert layer_name == "M1"
        assert b"".join(reader.iter_output(manifest, manifest.results[0].relative_path)) == data
        return Path("published")

    monkeypatch.setattr(rebuild, "materialize_plugin_result", publish)
    assert rebuild.rebuild_plugin_results(service, job.project_id) == [Path("published")]
    service.uow_factory.blobs.iter_bytes.assert_called_once_with(sha256(data).hexdigest())
    assert not service.agent_gateway.mock_calls


def test_rebuild_rejects_uncommitted_version(imported):
    from kraken_server.rebuild_plugin_results import rebuild_plugin_results

    service, job, event, _ = imported
    event.payload["artifact_version_ids"] = []
    with pytest.raises(ValueError, match="верс"):
        rebuild_plugin_results(service, job.project_id)


def test_rebuild_skips_removed_work_and_unapproved_results(imported):
    from kraken_server.rebuild_plugin_results import rebuild_plugin_results

    service, job, imported_event, _ = imported
    removed = SimpleNamespace(payload={"plugin_job_id": job.id})
    streams = {f"layer-pipeline:{job.layer_id}": (removed,), f"plugin-job:{job.id}": (imported_event,)}
    service.events.load_stream.side_effect = lambda stream, **_: streams.get(stream, ())
    assert rebuild_plugin_results(service, job.project_id) == []
    service.events.load_stream.return_value = ()
    service.events.load_stream.side_effect = None
    assert rebuild_plugin_results(service, job.project_id) == []
    service.uow_factory.blobs.iter_bytes.assert_not_called()
