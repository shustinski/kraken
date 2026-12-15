from dataclasses import replace
from uuid import uuid4
from hashlib import sha256


import pytest

from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.workflows import PluginInputV1
from tests.test_agent_queue_admission import manifest
from kraken_server.plugin_batches import build_batches, combine_results
from kraken_core.plugin_protocol import PluginResultManifest, PluginFrameOutput


pytest_plugins = ["tests.test_admin_project_workflows"]


def selected_manifest():
    original = manifest()
    selection = FrameSelectionV1.rectangle(1, 1, 5, 1)
    inputs = tuple(
        PluginInputV1(point.frame_id(original.project_id), str(uuid4()), "a" * 64, f"inputs/{point.x}.png")
        for point in selection.iter_coordinates()
    )
    return replace(
        original,
        selection=selection,
        inputs=inputs,
        parameters={
            "compute_host_ids": [str(uuid4())],
            "compute_batch_size": 2,
            "execution_mode": "headless",
            "input_media_types": {item.artifact_version_id: "image/png" for item in inputs},
        },
    )


def result_for(child):
    return PluginResultManifest(
        job_id=child.job_id,
        plugin_id="contour",
        plugin_version="1",
        outcome="succeeded",
        outputs=tuple(
            PluginFrameOutput(
                str(i),
                item.frame_id,
                f"outputs/{i}.cif",
                sha256(b"cif").hexdigest(),
                "application/x-cif",
                "vector",
            )
            for i, item in enumerate(reversed(child.inputs))
        ),
        applied_parameters={"settings": child.job_id},
    )


def test_batches_have_stable_identity_order_and_subset_inputs():
    parent = selected_manifest()
    children = build_batches(parent, 2)
    assert children == build_batches(parent, 2)
    assert [len(c.inputs) for c in children] == [2, 2, 1]
    assert [item for c in children for item in c.inputs] == list(parent.inputs)
    assert all(c.parameters["compute_host_ids"] == parent.parameters["compute_host_ids"] for c in children)
    for c in children:
        assert set(c.parameters["input_media_types"]) == {item.artifact_version_id for item in c.inputs}


def test_merge_preserves_frame_order_and_parameters_for_each_batch():
    parent = selected_manifest()
    children = build_batches(parent, 2)
    rows = [(child, result_for(child)) for child in children]
    merged = combine_results(parent.job_id, rows)
    assert [output.frame_id for output in merged.outputs] == [i.frame_id for i in parent.inputs]
    assert len(set(o.relative_path for o in merged.outputs)) == len(parent.inputs)
    assert merged.applied_parameters["compute_batches"][children[0].job_id]["settings"] == children[0].job_id
    assert len({o.relative_path.rsplit("/", 1)[-1] for o in merged.outputs}) == len(parent.inputs)
    assert merged.outcome == "succeeded"


def test_merge_rejects_cross_batch_frames():
    parent = selected_manifest()
    first, second, *_ = build_batches(parent, 2)
    foreign = replace(result_for(second), job_id=first.job_id)
    with pytest.raises(ValueError, match="frame"):
        combine_results(parent.job_id, [(first, foreign)])


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_queue_reuses_one_logical_job_and_merges_after_restart(tmp_path, backend, request):
    import sqlalchemy as sa
    from kraken_server.agent_auth import AgentIdentity
    from kraken_server.agent_gateway import PostgresAgentGateway
    from kraken_server.plugin_batch_queue import reconcile_batches

    from kraken_manager.infrastructure.blob.filesystem import FilesystemBlobStore

    engine = (
        request.getfixturevalue("database")[0].engine
        if backend == "postgres"
        else sa.create_engine("sqlite:///" + str(tmp_path / "queue.sqlite3"))
    )
    queue = PostgresAgentGateway(engine, None, FilesystemBlobStore(tmp_path / "storage"))
    if backend == "sqlite":
        queue.metadata.create_all(engine)
    job = selected_manifest()
    selected = ["fast", "slow"]
    job = replace(job, parameters=dict(job.parameters) | {"compute_host_ids": selected})
    queue.submit(job)
    queue.submit(job)
    identities = {host: AgentIdentity(host, host, frozenset({job.capability})) for host in (*selected, "unselected")}
    for host in (*selected, "unselected"):
        queue.record_presence(
            identities[host],
            dict(
                host_id=host,
                plugin_id="contour",
                hostname=host,
                hardware={},
                resources=dict(cpu_threads=1, memory_mb=256, workers=1, device="cpu", vram_mb=0),
            ),
        )

    def lease(host):
        return queue.lease(identities[host], host_id=host, plugin_id="contour")

    assert lease("unselected") is None
    assert queue.lease(identities["unselected"]) is None
    first, second = lease("slow"), lease("fast")
    assert first["job_id"] != second["job_id"]

    def publish(offer, host):
        agent = replace(identities[host], lease_claim=offer["lease_claim"])
        child = queue.manifest(offer["job_id"], agent)
        result = result_for(child)
        for output in result.outputs:
            queue.upload_output(child.job_id, output.output_id, agent, [b"cif"], expected_sha256=output.sha256)
        queue.publish(child.job_id, agent, result.to_dict())
        return agent

    def complete(offer, host):
        agent = publish(offer, host)
        queue.finish(
            offer["job_id"], agent, failed=False, import_result=lambda: pytest.fail("Child is not a project job")
        )

    complete(second, "fast")
    third = lease("fast")
    assert len(third["manifest"]["inputs"]) == 1
    complete(third, "fast")
    assert lease("fast") is None
    assert queue.job_execution_state(job.project_id, job.job_id)["progress"] == {"completed": 3, "total": 5}
    # Slow computer disappears after uploading its final publication. The fast
    # computer only acknowledges the existing result after the lease expires.
    from datetime import UTC, datetime, timedelta

    publish(first, "slow")
    with engine.begin() as connection:
        connection.execute(
            queue.jobs.update()
            .where(queue.jobs.c.job_id == first["job_id"])
            .values(lease_until=datetime.now(UTC) - timedelta(seconds=1))
        )
    reclaimed = lease("fast")
    assert reclaimed["result_ready"] and reclaimed["job_id"] == first["job_id"]
    queue.finish(first["job_id"], replace(identities["fast"], lease_claim=reclaimed["lease_claim"]), failed=False)
    reopened = PostgresAgentGateway(engine, None, None)
    imported = []

    def interrupt_import(*_):
        raise ConnectionError("simulated shutdown before project import")

    reconcile_batches(reopened, interrupt_import)
    reconcile_batches(reopened, lambda identifier, pubs: imported.append((identifier, pubs)))
    reconcile_batches(reopened, lambda *_: pytest.fail("Imported twice"))
    [(identifier, [result])] = imported
    assert identifier == job.job_id
    settings = result["applied_parameters"]["compute_batches"]
    assert settings[first["job_id"]]["compute_host_id"] == "slow"
    assert settings[second["job_id"]]["compute_host_id"] == "fast"
    assert [output["frame_id"] for output in result["outputs"]] == [item.frame_id for item in job.inputs]
    assert queue.completed_publications_for(identifier) == (result,)
    assert len(queue.output_blobs(identifier)) == len(job.inputs)
    assert queue.output_blob(identifier, result["outputs"][0]["output_id"]).size_bytes == 3
    again = replace(job, job_id=str(uuid4()))
    queue.submit(again)
    running = lease("fast")
    assert running is not None
    queue.cancel(again.job_id)
    queue.submit(again)
    assert lease("slow") is None
    with pytest.raises(PermissionError):
        queue.finish(running["job_id"], replace(identities["fast"], lease_claim=running["lease_claim"]), failed=True)
    engine.dispose()


def test_merged_publication_imports_each_frame_once_with_its_own_provenance(tmp_path):
    from kraken_manager.application.dto import CommandContext, SubmitPluginJobCommand, ImportPluginResultCommand
    from kraken_manager.application.plugin_jobs import SubmitPluginJobHandler
    from kraken_manager.infrastructure.plugin.result_reader import domain_result_from_transport
    from tests.test_plugin_job_application import Fixture, Clock

    fixture = Fixture(frame_count=5)
    fixture.gateway.validate_compute_request = lambda *_: None
    context = CommandContext(actor=fixture.actor, idempotency_key="pool")
    job = SubmitPluginJobHandler(fixture.factory, fixture.profiles, Clock(), fixture.gateway)(
        SubmitPluginJobCommand(
            context=context,
            project_id=fixture.project.id,
            layer_id=fixture.layer.id,
            target_representation_id=fixture.target.id,
            selection=fixture.selection,
            inputs=fixture.inputs,
            capability="frames.vectorize.v1",
            parameters={"compute_host_ids": ["selected"], "execution_mode": "headless"},
        )
    )
    (parent,) = fixture.gateway.submitted
    rows = [(child, result_for(child)) for child in build_batches(parent, 2)]
    merged = combine_results(job.id, rows)
    for output in merged.outputs:
        fixture.reader.files[output.relative_path] = b"cif"
    command = ImportPluginResultCommand(
        context=replace(context, idempotency_key="merged"), manifest=domain_result_from_transport(merged)
    )
    first = fixture.importer()(command)
    assert first.job.state.value == "succeeded"
    assert [version.input_version_ids[0] for version in first.versions] == [
        item.artifact_version_id for item in parent.inputs
    ]
    assert [v.parameters["compute_batch_id"] for v in first.versions] == [c.job_id for c, _ in rows for _ in c.inputs]
    assert fixture.importer()(command).already_imported
    assert fixture.reader.reads == 5


def test_invalid_selection_and_local_fallback_rejected_before_project_event():
    from kraken_manager.application.dto import CommandContext, SubmitPluginJobCommand
    from kraken_manager.application.errors import ConflictError
    from kraken_manager.application.plugin_jobs import SubmitPluginJobHandler
    from kraken_server.plugin_batches import compute_batch_size
    from tests.test_plugin_job_application import Fixture, Clock

    f = Fixture()
    args = {"compute_host_ids": ["host"], "execution_mode": "headless"}
    assert compute_batch_size("dataset.model.train.v1", args) is None
    for changes in ({"compute_host_ids": []}, {"compute_batch_size": False}, {"execution_host": "desktop"}):
        with pytest.raises(ValueError):
            compute_batch_size("frames.vectorize.v1", args | changes)
    with pytest.raises(ConflictError, match="persistent server queue"):
        SubmitPluginJobHandler(f.factory, f.profiles, Clock(), f.gateway)(
            SubmitPluginJobCommand(
                context=CommandContext(actor=f.actor, idempotency_key="reject"),
                project_id=f.project.id,
                layer_id=f.layer.id,
                target_representation_id=f.target.id,
                selection=f.selection,
                inputs=f.inputs,
                capability="frames.vectorize.v1",
                parameters=args,
            )
        )
    assert not f.gateway.submitted
    assert not f.factory.uow.projections.jobs


def test_dataset_prepare_selects_compute_without_per_frame_batching():
    """A headless dataset build publishes one archive for the whole selection, so
    it must be selectable on a compute computer (like training) yet never split into
    per-frame batches. Before this it was rejected outright with ``cannot run on
    selected computers``, which made headless sampling impossible to schedule."""
    from kraken_server.plugin_batches import UNBATCHED_COMPUTE_OPERATIONS, compute_batch_size

    args = {"compute_host_ids": ["host"], "execution_mode": "headless", "compute_batch_size": 4}
    assert "frames.dataset.prepare.v1" in UNBATCHED_COMPUTE_OPERATIONS
    assert compute_batch_size("frames.dataset.prepare.v1", args) is None
    with pytest.raises(ValueError, match="headless"):
        compute_batch_size("frames.dataset.prepare.v1", args | {"execution_host": "desktop"})
    with pytest.raises(ValueError, match="cannot run on selected computers"):
        compute_batch_size("frames.unknown.v9", args)


def test_repeated_native_input_names_retain_their_frames_and_hashes():
    from kraken_server.plugin_batches import unique_input_stems
    from pathlib import PurePosixPath

    manifest = selected_manifest()
    assert unique_input_stems(manifest) is manifest
    manifest = replace(
        manifest,
        inputs=tuple(
            replace(item, relative_path=f"inputs/{index}/image.png") for index, item in enumerate(manifest.inputs)
        ),
    )
    normalized = unique_input_stems(manifest)
    assert len({PurePosixPath(item.relative_path).stem for item in normalized.inputs}) == len(manifest.inputs)
    assert all(
        replace(before, relative_path=after.relative_path) == after
        for before, after in zip(manifest.inputs, normalized.inputs, strict=True)
    )
