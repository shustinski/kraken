"""Point and filtered catalog reads retain project isolation, archived blobs and version history."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from kraken_manager.domain.artifacts import ArtifactScope, ArtifactSeries, ArtifactVersion, BlobRef
from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.work_orders import WorkKind, WorkOrder, WorkPlacement
from kraken_manager.infrastructure.filesystem import SQLiteProjectionStore

pytest_plugins = ["tests.test_admin_project_workflows"]


@pytest.fixture(params=("sqlite", "postgres"))
def store(request, tmp_path):
    if request.param == "sqlite":
        return SQLiteProjectionStore(tmp_path, str(uuid4()))
    services, _, _, _ = request.getfixturevalue("database")
    return services.projections


def test_artifact_catalog_and_managed_digest_are_scoped(store):
    project, layer, actor = (str(uuid4()) for _ in range(3))
    series = ArtifactSeries(id=str(uuid4()), project_id=project, layer_id=layer,
                            name="Files", scope=ArtifactScope.LAYER_ATTACHMENT)
    store.save_artifact_series(series)
    assert store.list_artifact_series(project, series_ids=(series.id,)) == (series,)
    assert store.list_artifact_series(project, series_ids=()) == ()
    assert store.list_artifact_series(project, scopes=(ArtifactScope.FRAME_REPRESENTATION,)) == ()
    model = ArtifactVersion.managed(series_id=series.id, blob=BlobRef("a" * 64, 1),
                                    media_type="application/octet-stream", filename="net.onnx",
                                    parameters={"artifact_role": "model"}, author_principal_id=actor)
    store.save_artifact_version(model, activate=True)
    assert store.artifact_version_catalog(project, "model", layer_id=layer) == (("Files", layer, model),)
    assert not store.artifact_version_catalog(project, "model", layer_id=str(uuid4()))
    for day in (1, 2):
        dataset = ArtifactVersion.managed(series_id=series.id, blob=BlobRef("b" * 64, 1),
            media_type="application/zip", filename="data.zip", author_principal_id=actor,
            parameters={"plugin_output_role": "dataset"}, created_at=datetime(2026, 1, day, tzinfo=UTC))
        store.save_artifact_version(dataset, activate=True)
    conflict = replace(dataset, id=str(uuid4()), created_at=dataset.created_at + timedelta(days=1),
                       parameters={"artifact_role": "dataset", "plugin_output_role": "model"})
    store.save_artifact_version(conflict, activate=True)
    no_role = replace(conflict, id=str(uuid4()), parameters={"artifact_role": None, "plugin_output_role": "dataset"})
    store.save_artifact_version(no_role, activate=True)
    assert store.artifact_version_catalog(project, "dataset", layer_id=layer) == (("Files", layer, dataset),)
    store.save_artifact_series(replace(series, archived=True, revision=1))
    assert not store.artifact_version_catalog(project, "managed_attachment")
    assert store.artifact_version_by_digest(project, model.sha256) == model
    assert store.artifact_version_by_digest(str(uuid4()), model.sha256) is None


def test_work_orders_filter_assignees_and_keys_before_return(store):
    project, layer, actor, assignee = (str(uuid4()) for _ in range(4))
    order = WorkOrder.create(project_id=project, layer_id=layer, created_by=actor, assignee_id=assignee,
                             kind=WorkKind.VECTORIZE, placement=WorkPlacement.SERVER, destination="server-work",
                             frame_count=1, selection=FrameSelectionV1.rectangle(1, 1, 1, 1), idempotency_key="first")
    store.save_work_order(order)
    linked = replace(order, id=str(uuid4()), assignee_id=str(uuid4()), idempotency_key="second", related_job_id=str(uuid4()))
    store.save_work_order(linked)
    assert store.file_work_job_ids(project, (linked.related_job_id, str(uuid4()))) == {linked.related_job_id}
    assert not store.file_work_job_ids(str(uuid4()), (linked.related_job_id,))
    assert store.list_work_orders(project, assignee_ids=(assignee,)) == (order,)
    assert store.list_work_orders(project, assignee_ids=()) == ()
    assert store.list_work_orders(project, idempotency_key="first") == (order,)
    assert not store.list_work_orders(str(uuid4()), idempotency_key="first")


def test_source_preview_returns_digests_and_full_count_with_bounded_rows(tmp_path):
    project, layer, representation, actor = (str(uuid4()) for _ in range(4))
    store = SQLiteProjectionStore(tmp_path, project)
    expected = {}
    for n in range(103):
        series = ArtifactSeries.for_frame(project_id=project, layer_id=layer, representation_id=representation,
                                          frame_id=str(uuid4()), name=str(n))
        store.save_artifact_series(series)
        version = ArtifactVersion.managed(series_id=series.id, blob=BlobRef(f"{n:064x}", 1), filename=f"{n}.png",
                                          media_type="image/png", author_principal_id=actor)
        store.save_artifact_version(version, activate=True)
        expected[series.id] = (version.filename, version.id, version.sha256)
    total, rows = store.source_version_preview(project, layer, representation)
    assert total == 103
    assert rows == tuple(expected[key] for key in sorted(expected)[:100])


def test_remote_catalog_and_digest_use_single_scoped_http_reads(database, monkeypatch):
    from fastapi.testclient import TestClient
    from kraken_hub.infrastructure.remote.client import RemoteServerProjectService
    from kraken_server.app import SessionPrincipal, create_app
    from kraken_server.services import CommandContext
    from tests.test_admin_project_workflows import project as create_project

    server, _, owner, _ = database
    project = create_project(server, owner)
    project_id = project["project_id"]
    foreign_id = create_project(server, owner, "Other")["project_id"]
    layer = server.create_layer(project_id, {"name": "M1", "type": "metal", "order": 0},
                                CommandContext(owner.id, "layer", project["revision"]))
    layer_id = layer["layer_id"]
    series = ArtifactSeries(id=str(uuid4()), project_id=project_id, layer_id=layer_id,
                            name="Weights", scope=ArtifactScope.LAYER_ATTACHMENT)
    server.projections.save_artifact_series(series)
    version = ArtifactVersion.managed(series_id=series.id, blob=BlobRef("a" * 64, 2),
        media_type="application/octet-stream", filename="net.onnx", author_principal_id=owner.id,
        parameters={"artifact_role": "model"})
    server.projections.save_artifact_version(version, activate=True)
    app = create_app(services=server, session_resolver=lambda _: SessionPrincipal(str(owner.id), "local", "owner"))
    remote = object.__new__(RemoteServerProjectService)
    calls = []
    with TestClient(app) as client:
        def call(method, path):
            calls.append(path)
            response = client.request(method, path, headers={"Authorization": "Bearer reader"})
            response.raise_for_status()
            return response.json()

        monkeypatch.setattr(remote, "_call", call)
        assert remote.artifact_version_by_digest(project_id, version.sha256) == version
        assert remote.artifact_version_catalog(project_id, "model", layer_id=layer_id) == (("Weights", layer_id, version),)
        assert len(calls) == 2
        assert client.get(f"/api/v1/projects/{foreign_id}/artifact-digests/{version.sha256}",
                          headers={"Authorization": "Bearer reader"}).status_code == 404


def test_representation_count_resolves_parent_coordinates_and_skips_unplaced_files(store):
    from kraken_manager.domain.project import GridOrientation, Project, ProjectState

    project, layer, rep, actor = (str(uuid4()) for _ in range(4))
    store.save_project(Project(project, "Count", 3, 2, GridOrientation.Y_DOWN, "test",
                               ProjectState.ACTIVE, 1, datetime.now(UTC)))
    for i, coordinates in enumerate(({"x": 1, "y": 1}, {"x": 4, "y": 1}, {"x": "2", "y": 2})):
        series = ArtifactSeries.for_frame(project_id=project, layer_id=layer, representation_id=rep,
                                          frame_id=str(uuid4()), name=str(i))
        store.save_artifact_series(series)
        root = ArtifactVersion.managed(series_id=series.id, blob=BlobRef("a" * 64, 1),
                                       filename="a.cif", media_type="application/octet-stream",
                                       parameters=coordinates, author_principal_id=actor)
        store.save_artifact_version(root, activate=True)
        store.save_artifact_version(replace(root, id=str(uuid4()), parameters={}, parent_version_id=root.id),
                                    activate=True)
    assert store.representation_frame_count(project, layer, rep) == 1
    assert store.representation_frame_count(project, layer, str(uuid4())) == 0
