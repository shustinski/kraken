"""The readable CIF workspace is rebuilt from committed version identities."""

import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from kraken_manager.domain.artifacts import ArtifactSeries, ArtifactVersion, ExternalReference
from kraken_manager.domain.project import (
    Layer,
    LayerType,
    Project,
    Representation,
    RepresentationKind,
    RepresentationPurpose,
    StructureState,
)
from kraken_manager.infrastructure.blob.filesystem import FilesystemBlobStore
from kraken_manager.infrastructure.workspace_files import WorkspaceFileService, WorkspaceRegistry
from kraken_server.vector_sets import synchronize_vector_layer, vector_set_directory


@pytest.fixture
def workspace(tmp_path):
    project = Project.create(name="Project", width=2, height=1, storage_profile="test")
    layer = Layer.create(project_id=project.id, name="Metal", type=LayerType.METAL, order=0)
    representations = [
        Representation.create(
            project_id=project.id,
            layer_id=layer.id,
            name=f"CIF {i}",
            kind=RepresentationKind.VECTOR,
            purpose=RepresentationPurpose.VECTOR,
            active=i == 1,
        )
        for i in (1, 2)
    ]
    files = WorkspaceFileService(WorkspaceRegistry(tmp_path / "catalog"))
    source, derived = tmp_path / "source", tmp_path / "derived"
    source.mkdir()
    derived.mkdir()
    binding = files.create_project(
        project_id=str(project.id), project_name="Project", source_root=source, derived_root=derived
    )
    blobs = FilesystemBlobStore(tmp_path / "blobs")
    series, versions, active = [], {}, {}
    for index, representation in enumerate(representations):
        item = ArtifactSeries.for_frame(
            project_id=project.id,
            layer_id=layer.id,
            representation_id=representation.id,
            frame_id=project.frame_id_at(1, 1),
            name="0000.cif",
        )
        stored = blobs.put(f"L M{index}; E;".encode())
        version = ArtifactVersion.managed(
            series_id=item.id,
            blob=stored.blob,
            media_type="application/x-cif",
            filename=item.name,
            author_principal_id=str(uuid4()),
        )
        series.append(item)
        versions[str(version.id)] = version
        active[str(item.id)] = version
    batches, events = [], {}
    projections = SimpleNamespace(
        get_project=lambda _: project,
        get_layer=lambda _: layer,
        get_representation=lambda identifier: next(r for r in representations if str(r.id) == str(identifier)),
        list_representations=lambda *_a, **_k: tuple(representations),
        list_artifact_series=lambda *_a, **kw: tuple(
            s for s in series if s.representation_id == kw["representation_id"]
        ),
        list_active_artifact_versions=lambda ids: {str(i): active[str(i)] for i in ids},
        get_artifact_version=lambda identifier: versions[str(identifier)],
        get_artifact_series=lambda identifier: next(s for s in series if str(s.id) == str(identifier)),
        list_artifact_versions_for_series=lambda ids: {
            str(i): tuple(v for v in versions.values() if v.series_id == i) for i in ids
        },
        list_review_batches=lambda *_a, **_k: tuple(batches),
    )
    service = SimpleNamespace(
        projections=projections,
        workspace_files=files,
        uow_factory=SimpleNamespace(blobs=blobs),
        events=SimpleNamespace(load_stream=lambda stream, **_k: events.get(stream, ())),
        resolve_storage_path=Path,
    )
    return SimpleNamespace(
        service=service,
        project=project,
        layer=layer,
        reps=representations,
        series=series,
        versions=versions,
        active=active,
        blobs=blobs,
        batches=batches,
        events=events,
        root=Path(binding.derived_project_dir) / "vectors" / layer.name,
    )


def sync(w):
    return synchronize_vector_layer(w.service, str(w.project.id), str(w.layer.id))


def rows(w):
    with (w.root / "Состояние слоя.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def test_switch_restores_accepted_bytes_and_never_changes_originals(workspace):
    w = workspace
    sync(w)
    original = w.active[str(w.series[0].id)]
    accepted = ArtifactVersion.managed(
        series_id=original.series_id,
        blob=w.blobs.put(b"accepted").blob,
        media_type=original.media_type,
        filename=original.filename,
        author_principal_id=original.author_principal_id,
        parent_version_id=original.id,
    )
    w.versions[str(accepted.id)] = accepted
    w.active[str(original.series_id)] = accepted
    batch = SimpleNamespace(id="review", items=(), state=SimpleNamespace(value="completed"))
    w.batches.append(batch)
    w.events["review-batch:review"] = [
        SimpleNamespace(event_type="ReviewBatchAccepted", payload={"candidate_version_ids": [str(accepted.id)]})
    ]
    sync(w)
    assert (w.root / "Текущий" / "0000.cif").read_bytes() == b"accepted"
    assert rows(w)[0]["Статус проверки"] == "Проверен"
    first_set = vector_set_directory(w.service, str(w.project.id), str(w.layer.id), str(w.reps[0].id))
    assert (first_set / "Исходные" / "0000.cif").read_bytes() == b"L M0; E;"
    w.reps[:] = [replace(w.reps[0], active=False), replace(w.reps[1], active=True)]
    sync(w)
    assert (w.root / "Текущий" / "0000.cif").read_bytes() == b"L M1; E;"
    assert rows(w)[0]["Статус проверки"] == "Не проверен"
    w.reps[:] = [replace(w.reps[0], active=True), replace(w.reps[1], active=False)]
    sync(w)
    assert (w.root / "Текущий" / "0000.cif").read_bytes() == b"accepted"
    assert rows(w)[0]["Статус проверки"] == "Проверен"


def test_old_set_uses_root_version_for_originals(workspace):
    w = workspace
    original = w.active[str(w.series[0].id)]
    edited = ArtifactVersion.managed(
        series_id=original.series_id,
        blob=w.blobs.put(b"old accepted").blob,
        media_type=original.media_type,
        filename=original.filename,
        author_principal_id=original.author_principal_id,
        parent_version_id=original.id,
    )
    w.versions[str(edited.id)] = edited
    w.active[str(original.series_id)] = edited
    sync(w)
    directory = vector_set_directory(w.service, str(w.project.id), str(w.layer.id), str(w.reps[0].id))
    assert (directory / "Исходные" / "0000.cif").read_bytes() == b"L M0; E;"
    assert (w.root / "Текущий" / "0000.cif").read_bytes() == b"old accepted"


def test_corrupt_blob_keeps_previous_current_and_state(workspace, monkeypatch):
    w = workspace
    sync(w)
    before = (w.root / "Состояние слоя.csv").read_bytes()
    w.reps[:] = [replace(w.reps[0], active=False), replace(w.reps[1], active=True)]
    monkeypatch.setattr(w.blobs, "iter_bytes", lambda *_a: iter((b"corrupt",)))
    with pytest.raises(ValueError, match="SHA-256"):
        sync(w)
    assert (w.root / "Текущий" / "0000.cif").read_bytes() == b"L M0; E;"
    assert (w.root / "Состояние слоя.csv").read_bytes() == before


def test_new_smaller_set_removes_previous_extra_frames(workspace):
    w = workspace
    first = w.series[0]
    item = ArtifactSeries.for_frame(
        project_id=w.project.id,
        layer_id=w.layer.id,
        representation_id=first.representation_id,
        frame_id=w.project.frame_id_at(2, 1),
        name="0001.cif",
    )
    version = ArtifactVersion.managed(
        series_id=item.id,
        blob=w.blobs.put(b"second frame").blob,
        media_type="application/x-cif",
        filename=item.name,
        author_principal_id=str(uuid4()),
    )
    w.series.append(item)
    w.versions[str(version.id)] = version
    w.active[str(item.id)] = version
    sync(w)
    assert len(list((w.root / "Текущий").iterdir())) == 2
    w.reps[:] = [replace(w.reps[0], active=False), replace(w.reps[1], active=True)]
    sync(w)
    assert [p.name for p in (w.root / "Текущий").iterdir()] == ["0000.cif"]
    assert len(rows(w)) == 1


def test_backfill_all_sets_and_skip_unchanged_original_blobs(workspace, monkeypatch):
    w = workspace
    result = synchronize_vector_layer(w.service, str(w.project.id), str(w.layer.id), include_all_sets=True)
    assert result["sets"] == 2
    calls = []
    original_read = w.blobs.iter_bytes

    def read(blob):
        calls.append(blob.sha256)
        return original_read(blob)

    monkeypatch.setattr(w.blobs, "iter_bytes", read)
    sync(w)
    assert calls == []


def test_manual_current_files_are_preserved_on_first_and_later_sync(workspace):
    w = workspace
    current = w.root / "Текущий"
    current.mkdir(parents=True)
    (current / "manual.cif").write_bytes(b"manual data")
    result = sync(w)
    assert (Path(result["preserved_current"]) / "manual.cif").read_bytes() == b"manual data"
    (current / "0000.cif").write_bytes(b"manual edit")
    result = sync(w)
    assert (Path(result["preserved_current"]) / "0000.cif").read_bytes() == b"manual edit"
    assert (current / "0000.cif").read_bytes() == b"L M0; E;"


def test_unaccepted_unchanged_return_does_not_mark_checked_and_rereview_keeps_acceptance(workspace):
    w = workspace
    version = w.active[str(w.series[0].id)]
    item = SimpleNamespace(vector_version_id=version.id)
    batch = SimpleNamespace(id="review", items=(item,), state=SimpleNamespace(value="awaiting_acceptance"))
    w.batches.append(batch)
    w.events["review-batch:review"] = [
        SimpleNamespace(
            event_type="ReviewReturnCommitted",
            payload={
                "confirmed_files": [{"unchanged": True, "version_id": str(version.id)}],
                "comparisons": [{"status": "unchanged", "expected_version_id": str(version.id)}],
            },
        )
    ]
    sync(w)
    assert rows(w)[0]["Статус проверки"] == "Не проверен"
    assert rows(w)[0]["Текущая проверка"] == "Ожидает принятия"
    w.events["review-batch:review"].append(
        SimpleNamespace(
            event_type="ReviewBatchAccepted",
            payload={"confirmed_version_ids": [str(version.id)], "candidate_version_ids": []},
        )
    )
    batch.state.value = "completed"
    w.batches.append(SimpleNamespace(id="rereview", items=(item,), state=SimpleNamespace(value="issued")))
    sync(w)
    assert rows(w)[0]["Статус проверки"] == "Проверен"
    assert rows(w)[0]["Текущая проверка"] == "На проверке"


def test_unaccepted_branch_versions_are_archived_but_not_current(workspace):
    w = workspace
    original = w.active[str(w.series[0].id)]
    for data in (b"candidate one", b"candidate two"):
        candidate = ArtifactVersion.managed(
            series_id=original.series_id,
            blob=w.blobs.put(data).blob,
            media_type=original.media_type,
            filename=original.filename,
            author_principal_id=original.author_principal_id,
            parent_version_id=original.id,
        )
        w.versions[str(candidate.id)] = candidate
    sync(w)
    directory = vector_set_directory(w.service, str(w.project.id), str(w.layer.id), str(w.reps[0].id))
    assert {p.read_bytes() for p in (directory / "Версии").iterdir()} == {b"candidate one", b"candidate two"}
    assert (w.root / "Текущий" / "0000.cif").read_bytes() == b"L M0; E;"


def test_archived_sets_and_series_are_backfilled_but_not_current(workspace):
    w = workspace
    w.reps[1] = replace(w.reps[1], state=StructureState.ARCHIVED)
    w.series[0] = replace(w.series[0], archived=True)
    result = synchronize_vector_layer(w.service, str(w.project.id), str(w.layer.id), include_all_sets=True)
    assert result["sets"] == 2
    assert result["current_files"] == 0
    assert list((w.root / "Текущий").iterdir()) == []
    for rep in w.reps:
        directory = vector_set_directory(w.service, str(w.project.id), str(w.layer.id), str(rep.id))
        assert (directory / "Исходные" / "0000.cif").is_file()


@pytest.mark.parametrize("allowed", [True, False])
def test_external_file_uri_must_be_under_registered_root(workspace, tmp_path, allowed):
    w = workspace
    original = w.active[str(w.series[0].id)]
    path = (w.root.parent.parent if allowed else tmp_path) / "external.cif"
    path.write_bytes(b"L M0; E;")
    external = replace(
        original,
        blob=None,
        external=ExternalReference(
            uri=path.as_uri(), fingerprint_sha256=original.sha256, observed_size_bytes=original.size_bytes
        ),
    )
    w.active[str(original.series_id)] = external
    w.versions[str(original.id)] = external
    if allowed:
        sync(w)
        assert (w.root / "Текущий" / "0000.cif").read_bytes() == path.read_bytes()
    else:
        with pytest.raises(ValueError, match="outside trusted"):
            sync(w)
        assert not (w.root / "Текущий").exists()


def test_external_unc_path_is_rejected_without_network_read(workspace):
    from kraken_server.vector_sets import _content

    w = workspace
    original = w.active[str(w.series[0].id)]
    external = replace(
        original,
        blob=None,
        external=ExternalReference(
            uri="file://untrusted-host/share/file.cif",
            fingerprint_sha256=original.sha256,
            observed_size_bytes=original.size_bytes,
        ),
    )
    with pytest.raises(ValueError, match="outside trusted"):
        tuple(_content(w.service, external))


def test_changed_history_archive_is_rejected_without_replacing_current(workspace):
    w = workspace
    original = w.active[str(w.series[0].id)]
    candidate = ArtifactVersion.managed(
        series_id=original.series_id,
        blob=w.blobs.put(b"candidate").blob,
        media_type=original.media_type,
        filename=original.filename,
        author_principal_id=original.author_principal_id,
        parent_version_id=original.id,
    )
    w.versions[str(candidate.id)] = candidate
    sync(w)
    directory = vector_set_directory(w.service, str(w.project.id), str(w.layer.id), str(w.reps[0].id))
    archive = next((directory / "Версии").iterdir())
    archive.write_bytes(b"manual changed history")
    with pytest.raises(ValueError, match="Historical CIF was changed"):
        sync(w)
    assert archive.read_bytes() == b"manual changed history"
    assert (w.root / "Текущий" / "0000.cif").read_bytes() == b"L M0; E;"


def test_duplicate_filenames_get_distinct_stable_names(workspace):
    w = workspace
    first = w.series[0]
    item = ArtifactSeries.for_frame(
        project_id=w.project.id,
        layer_id=w.layer.id,
        representation_id=first.representation_id,
        frame_id=w.project.frame_id_at(2, 1),
        name="0000.cif",
    )
    version = ArtifactVersion.managed(
        series_id=item.id,
        blob=w.blobs.put(b"other frame").blob,
        media_type="application/x-cif",
        filename=item.name,
        author_principal_id=str(uuid4()),
    )
    w.series.append(item)
    w.versions[str(version.id)] = version
    w.active[str(item.id)] = version
    sync(w)
    current = w.root / "Текущий"
    names = {p.name for p in current.iterdir()}
    assert names == {f"0000 — {str(first.id)[:8]}.cif", f"0000 — {str(item.id)[:8]}.cif"}
    sync(w)
    assert {p.name for p in current.iterdir()} == names


def test_failed_rollback_retains_previous_files(workspace, monkeypatch):
    from kraken_server import vector_sets

    w = workspace
    sync(w)
    original_rename = vector_sets.os.rename
    original_replace = vector_sets.os.replace

    def replace_file(source, destination):
        if Path(destination).name == "Состояние слоя.csv":
            raise OSError("CSV busy")
        return original_replace(source, destination)

    def rename_directory(source, destination):
        if Path(source).name.startswith(".previous-"):
            raise OSError("rollback refused")
        return original_rename(source, destination)

    monkeypatch.setattr(vector_sets.os, "replace", replace_file)
    monkeypatch.setattr(vector_sets.os, "rename", rename_directory)
    with pytest.raises(OSError, match="rollback refused"):
        sync(w)
    backups = list(w.root.glob(".previous-*"))
    assert len(backups) == 1
    assert (backups[0] / "0000.cif").read_bytes() == b"L M0; E;"


def test_first_issue_vector_reader_uses_current_and_detects_later_drift(workspace):
    from kraken_server.vector_sets import current_review_readers

    w = workspace
    sync(w)
    version = w.active[str(w.series[0].id)]
    item = SimpleNamespace(
        role="vector", artifact_version_id=version.id, sha256=version.sha256, relative_path="vectors/issued.cif"
    )
    image = SimpleNamespace(role="image", relative_path="images/issued.jpg")
    batch = SimpleNamespace(project_id=w.project.id, layer_id=w.layer.id)
    plan = SimpleNamespace(manifest=SimpleNamespace(files=(item, image)))

    def forbidden_blob():
        raise AssertionError("The first issue must read Current instead of blobs")

    def image_reader():
        return iter((b"image",))

    readers = current_review_readers(
        w.service, batch, plan, {item.relative_path: forbidden_blob, image.relative_path: image_reader}
    )
    assert readers[image.relative_path] is image_reader
    assert b"".join(readers[item.relative_path]()) == b"L M0; E;"
    (w.root / "Текущий" / "0000.cif").write_bytes(b"drift after preflight")
    with pytest.raises(ValueError, match="Current CIF changed while exporting"):
        b"".join(readers[item.relative_path]())
