"""Real PostgreSQL service entrypoints and physical review packages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_manager.domain.identity import Performer
from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
from kraken_manager.infrastructure.review.crypto import Ed25519KeyPair
from kraken_server.persistent_services import PostgresServerServices
from kraken_server.services import CommandContext
from kraken_server.vector_sets import vector_set_directory
from tests.test_admin_project_workflows import project

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_service_issue_return_accept_repeat_preserves_exact_current(database, tmp_path, monkeypatch):
    from kraken_server import vector_sets

    physical_reads = []
    original_reader = vector_sets._verified_current_chunks

    def record_current_read(path, root, digest, size_bytes):
        physical_reads.append(str(path))
        yield from original_reader(path, root, digest, size_bytes)

    monkeypatch.setattr(vector_sets, "_verified_current_chunks", record_current_read)
    previous, _accounts, owner, _config = database
    performers = PostgresPerformerStore(previous.engine)
    performer = performers.create(Performer.create(name="Проверяющий", color="#336699"))
    service = PostgresServerServices(
        previous.engine,
        previous.uow_factory,
        profiles=previous.profiles,
        performer_store=performers,
        review_key_pair=Ed25519KeyPair.generate(),
        workspace_files=previous.workspace_files,
        source_root=previous.source_root,
        derived_root=previous.derived_root,
    )
    created = project(service, owner, "Review archive E2E")
    project_id = created["project_id"]

    def context(key, revision=None):
        return CommandContext(str(owner.id), key, revision)

    layer = service.create_layer(
        project_id,
        {"name": "M1", "type": "metal", "order": 0},
        context("layer", service.get_project(project_id)["revision"]),
    )
    layer_id = layer["layer_id"]
    images = service.create_representation(
        project_id,
        layer_id,
        {"name": "Images", "kind": "image", "active": True},
        context("images", service.projections.get_layer(layer_id).revision),
    )
    vectors = service.create_representation(
        project_id,
        layer_id,
        {
            "name": "CIF",
            "kind": "vector",
            "active": True,
            "source_image_representation_id": images["representation_id"],
        },
        context("vectors", service.projections.get_layer(layer_id).revision),
    )
    frame_id = service.projections.get_project(project_id).frame_id_at(1, 1)
    original = b"DS 1 1 1;\nDF;\nE\n"
    changed = b"DS 1 1 1;\nP 0 0 1 0 1 1;\nDF;\nE\n"
    vector_series_id = None
    for representation, name, content in ((images, "source.png", b"image"), (vectors, "original-name.cif", original)):
        representation_id = representation["representation_id"]
        series_id = deterministic_frame_series_id(representation_id, frame_id)
        service.create_artifact_series(
            project_id,
            {
                "series_id": str(series_id),
                "scope": "frame_representation",
                "name": name,
                "layer_id": layer_id,
                "representation_id": representation_id,
                "frame_id": str(frame_id),
            },
            context("series-" + name),
        )
        service.add_managed_artifact_version(
            project_id,
            str(series_id),
            {
                "filename": name,
                "media_type": "application/octet-stream",
                "parameters": {"x": 1, "y": 1},
            },
            (content,),
            context("version-" + name, service.artifact_stream_revision(project_id, str(series_id))),
        )
        if representation is vectors:
            vector_series_id = str(series_id)
    set_directory = vector_set_directory(service, project_id, layer_id, vectors["representation_id"])
    binding = service.workspace_files.registry.get_project(project_id)
    current = Path(binding.derived_project_dir) / "vectors" / "M1" / "Текущий" / "original-name.cif"
    assert current.read_bytes() == original

    def issue(key):
        batch = service.create_review_batch(
            project_id,
            {
                "layer_id": layer_id,
                "image_representation_id": images["representation_id"],
                "vector_representation_id": vectors["representation_id"],
                "coordinates": [[1, 1]],
                "assignee_id": str(performer.id),
            },
            context("create-" + key, service.projections.get_layer(layer_id).revision),
        )
        package = tmp_path / key
        issued = service.export_review_package(
            project_id, batch["id"], str(package), context("export-" + key, batch["revision"])
        )
        return issued, package

    initial, package = issue("first")
    assert physical_reads == [str(current)]
    issued_file = next((package / "vectors").glob("*.cif"))
    assert issued_file.read_bytes() == original
    issued_file.write_bytes(changed)
    returned = service.commit_review_return(
        project_id, initial["id"], str(package), context("return-first", initial["revision"])
    )
    assert current.read_bytes() == original
    accepted = service.mutate_review_batch(
        project_id,
        initial["id"],
        {
            "action": "accept",
            "candidate_version_ids": [item["id"] for item in returned["candidate_versions"]],
        },
        context("accept-first", returned["batch"]["revision"]),
    )
    assert accepted["state"] == "completed"
    assert current.read_bytes() == changed
    accepted_version = service.get_active_artifact_version(project_id, vector_series_id)["id"]
    current.write_bytes(b"accidental edit")
    repeat, repeated_package = issue("repeat")
    assert physical_reads == [str(current), str(current)]
    assert current.read_bytes() == changed
    assert next((repeated_package / "vectors").glob("*.cif")).read_bytes() == changed
    assert repeat["items"][0]["vector_version_id"] == accepted_version
    unchanged = service.commit_review_return(
        project_id, repeat["id"], str(repeated_package), context("return-repeat", repeat["revision"])
    )
    assert unchanged["batch"]["state"] == "awaiting_acceptance"
    assert unchanged["candidate_versions"] == []
    service.mutate_review_batch(
        project_id,
        repeat["id"],
        {"action": "accept", "candidate_version_ids": []},
        context("accept-repeat", unchanged["batch"]["revision"]),
    )
    assert current.read_bytes() == changed
    assert (set_directory / "Исходные" / "original-name.cif").read_bytes() == original
    archives = list((set_directory / "Проверки").iterdir())
    assert len(archives) == 2
    for archive in archives:
        assert (archive / "Возврат 01" / "original-name.cif").read_bytes() == changed
        assert "Administrator" in (archive / "Решения.csv").read_text(encoding="utf-8-sig")
        assert (archive / "Выдано.csv").is_file()
    events = service.events.load_stream(f"review-batch:{repeat['id']}")
    assert [event.event_type for event in events] == [
        "ReviewBatchIssued",
        "ReviewReturnCommitted",
        "ReviewBatchAccepted",
    ]
    assert events[-1].payload["confirmed_version_ids"] == (accepted_version,)
    (tmp_path / "e2e-result.json").write_text(
        json.dumps(
            {
                "project_id": project_id,
                "batches": [initial["id"], repeat["id"]],
                "accepted_version": accepted_version,
                "current_sha256": hashlib.sha256(current.read_bytes()).hexdigest(),
                "archive_paths": [str(path) for path in archives],
                "verified_current_reads": physical_reads,
                "repeat_events": [event.event_type for event in events],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
