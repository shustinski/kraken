"""Approved plugin imports publish readable workspace files on both service paths."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import pytest

from kraken_core.plugin_protocol import PluginFrameOutput, PluginResultManifest
from kraken_manager.application.dto import CommandContext, SubmitPluginJobCommand
from kraken_manager.application.plugin_jobs import SubmitPluginJobHandler
from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.workflows import PluginInputV1
from kraken_server.services import CommandContext as ServerContext
from kraken_server.services import ConflictError as ServerConflictError, ValidationError as ServerValidationError
from kraken_manager.application.errors import ConflictError
from tests.test_admin_project_workflows import project
from tests.test_work_orders import _project_with_frames, _service

pytest_plugins = ["tests.test_admin_project_workflows"]


def _setup(database, tmp_path, kind):
    if kind == "embedded":
        service = _service(tmp_path)
        session, _, created, layer, images, _ = _project_with_frames(service, tmp_path / "inputs", with_vectors=False)
        actor = session.principal
        roots = (tmp_path / "workspace-source", tmp_path / "workspace-derived")
        for root in roots:
            root.mkdir()
        binding = service.workspace_files.create_project(
            project_id=str(created.id), project_name=created.name, source_root=roots[0], derived_root=roots[1]
        )
        uow_factory = service._uow(str(created.id))
        projection = service._projection(created.id)
        clock = service.clock
    else:
        service, _, actor, _ = database
        identifier = project(service, actor, "Result files")["project_id"]
        layer_payload = service.create_layer(
            identifier,
            {"name": "M1", "type": "metal", "order": 0},
            ServerContext(str(actor.id), "layer", service.get_project(identifier)["revision"]),
        )
        image_payload = service.create_representation(
            identifier,
            layer_payload["layer_id"],
            {"name": "Images", "kind": "image", "active": True},
            ServerContext(str(actor.id), "images", layer_payload["revision"]),
        )
        projection = service.projections
        created = projection.get_project(identifier)
        layer = projection.get_layer(layer_payload["layer_id"])
        images = projection.get_representation(image_payload["representation_id"])
        frame_id = created.frame_id_at(1, 1)
        series_id = deterministic_frame_series_id(images.id, frame_id)
        service.create_artifact_series(
            identifier,
            {
                "series_id": str(series_id),
                "scope": "frame_representation",
                "name": "1_1.png",
                "layer_id": str(layer.id),
                "representation_id": str(images.id),
                "frame_id": str(frame_id),
            },
            ServerContext(str(actor.id), "series", None),
        )
        service.add_managed_artifact_version(
            identifier,
            str(series_id),
            {"filename": "1_1.png", "media_type": "application/octet-stream"},
            (b"image",),
            ServerContext(str(actor.id), "input", service.artifact_stream_revision(identifier, str(series_id))),
        )
        binding = service.workspace_files.registry.get_project(identifier)
        uow_factory = service.uow_factory
        clock = service.clock
    version = projection.get_active_artifact_version(
        deterministic_frame_series_id(images.id, created.frame_id_at(1, 1))
    )
    return service, actor, created, layer, images, binding, uow_factory, clock, version


def _dataset():
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("images/sample.png", b"sample pixels")
        archive.writestr("cif/sample.cif", b"sample contour")
    return stream.getvalue()


@pytest.mark.parametrize("kind", ["embedded", "server"])
@pytest.mark.parametrize("outcome", ["succeeded", "partial", "failed", "cancelled"])
@pytest.mark.parametrize(
    "capability,role,media_type,filename,content,category",
    [
        ("frames.dataset.prepare.v1", "dataset", "application/zip", "dataset.zip", _dataset(), "dataset"),
        (
            "dataset.model.train.v1",
            "model",
            "application/octet-stream",
            "trained.model",
            b"model artifact fixture",
            "result",
        ),
        ("frames.binary-segment.v2", "binary-image", "image/png", "mask.png", b"binary image fixture", "result"),
        ("frames.confidence.v1", "confidence", "image/jpeg", "confidence.jpg", b"confidence image fixture", None),
    ],
    ids=["dataset", "model", "binary", "unhandled-confidence"],
)
def test_approved_import_materializes_and_retry_keeps_same_directory(
    database, tmp_path, kind, outcome, capability, role, media_type, filename, content, category
):
    service, actor, created, layer, images, binding, factory, clock, version = _setup(database, tmp_path, kind)
    gateway = SimpleNamespace(is_available=lambda *_: True, submit=lambda *_: None)
    job = SubmitPluginJobHandler(factory, service.profiles, clock, gateway)(
        SubmitPluginJobCommand(
            context=CommandContext(actor=actor, idempotency_key="submit"),
            project_id=created.id,
            layer_id=layer.id,
            target_representation_id=images.id,
            selection=FrameSelectionV1.rectangle(1, 1, 1, 1),
            capability=capability,
            inputs=(PluginInputV1(created.frame_id_at(1, 1), version.id, version.sha256, "inputs/1_1.png"),),
            parameters={},
        )
    )
    output = PluginFrameOutput(
        output_id=str(uuid4()),
        frame_id=str(created.frame_id_at(1, 1)),
        relative_path="outputs/" + filename,
        sha256=hashlib.sha256(content).hexdigest(),
        media_type=media_type,
        role=role,
    )
    manifest = PluginResultManifest(
        job_id=str(job.id), outcome=outcome, plugin_id="test-plugin", plugin_version="1", outputs=(output,)
    )
    (tmp_path / "publication.json").write_text(manifest.to_json(), encoding="utf-8")
    if kind == "embedded":
        destination = tmp_path / "staging" / str(job.id) / "outputs"
        destination.mkdir(parents=True)
        (destination / filename).write_bytes(content)

        def execute(confirm=False):
            return service.import_agent_result(
                principal=actor,
                result_payload=manifest.to_dict(),
                staging_root=tmp_path / "staging",
                confirm_partial=confirm,
            )
    else:
        stored = factory.blobs.put((content,)).blob
        service.agent_gateway = SimpleNamespace(
            publications_for=lambda *_: [manifest.to_dict()],
            output_blob=lambda *_: stored,
            completed_publications_for=lambda *_: [manifest.to_dict()],
        )

        def execute(confirm=False):
            if confirm:
                return service.confirm_partial_plugin_job(
                    str(created.id), str(job.id), ServerContext(str(actor.id), "confirm-partial", None)
                )
            return service.import_agent_result(str(job.id), object())

    if outcome in {"failed", "cancelled"}:
        with pytest.raises((ValueError, ServerValidationError), match="cannot publish"):
            execute()
        manifest = replace(manifest, outputs=())
    execute()
    if outcome in {"failed", "cancelled"}:
        assert service.workspace_files.registry.plugin_result_directories(str(created.id)) == {}
        return
    if outcome == "partial":
        assert service.workspace_files.registry.plugin_result_directories(str(created.id)) == {}
        execute(True)
    paths = service.workspace_files.registry.plugin_result_directories(str(created.id))
    if category is None:
        assert paths == {}
        return
    assert str(job.id) in paths
    relative = Path(paths[str(job.id)])
    assert relative.parts[:2] == (category, layer.name)
    destination = Path(binding.derived_project_dir) / relative
    assert (destination / filename).read_bytes() == content
    if category == "dataset":
        assert list(destination.rglob("sample.png"))
        assert list(destination.rglob("sample.cif"))
    execute()
    assert service.workspace_files.registry.plugin_result_directories(str(created.id)) == paths
    if kind == "embedded":
        (tmp_path / "staging" / str(job.id) / "outputs" / filename).unlink()
    else:

        def expired_upload(*_args):
            raise FileNotFoundError("Agent upload references were cleaned")

        service.agent_gateway.output_blob = expired_upload
    shutil.rmtree(destination)
    execute()
    assert (destination / filename).read_bytes() == content
    (tmp_path / "materialization.json").write_text(
        json.dumps(
            {
                "service": kind,
                "capability": capability,
                "outcome": outcome,
                "directory": str(destination),
                "sha256": hashlib.sha256((destination / filename).read_bytes()).hexdigest(),
                "recovered_without_agent_staging_or_upload_references": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if outcome == "succeeded":
        with factory() as uow:
            event = next(
                item
                for item in uow.event_store.load_stream(f"plugin-job:{job.id}")
                if item.event_type == "PluginJobCreated"
            )
        if kind == "embedded":
            service.remove_layer_pipeline_action(
                principal=actor, project_id=created.id, layer_id=layer.id, action_event_id=event.event_id
            )
        else:
            service.append_pipeline_event(
                str(created.id),
                {
                    "event_type": "LayerPipelineActionRemoved",
                    "layer_id": str(layer.id),
                    "action_event_id": event.event_id,
                    "remove_task": False,
                },
                ServerContext(
                    str(actor.id), "remove-result", service.events.current_revision(f"layer-pipeline:{layer.id}")
                ),
            )
        assert not destination.exists()
        assert service.workspace_files.registry.plugin_result_removed(str(created.id), str(job.id))
        with pytest.raises((ValueError, ConflictError, ServerConflictError), match="removed|unknown"):
            execute()
