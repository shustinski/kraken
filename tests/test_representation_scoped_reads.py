"""Representation selectors constrain storage without losing naming siblings."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from kraken_hub.composition.catalog import DualCatalogService
from kraken_hub.presentation.qt.parts.load_representations import LoadRepresentationsMixin
from kraken_manager.domain.common import LayerId, ProjectId
from kraken_manager.domain.project import Representation, RepresentationKind, RepresentationPurpose
from kraken_manager.infrastructure.filesystem import projection_store as sqlite_module
from kraken_manager.infrastructure.filesystem.unit_of_work import _StagedProjectionStore
from kraken_manager.infrastructure.postgres import projection_store as postgres_module

pytest_plugins = ["tests.test_admin_project_workflows"]


@pytest.fixture(params=("sqlite", "postgres"))
def projection(request, tmp_path):
    project_id = ProjectId(str(uuid4()))
    if request.param == "sqlite":
        return sqlite_module.SQLiteProjectionStore(tmp_path, str(project_id)), project_id, sqlite_module
    server, _, _, _ = request.getfixturevalue("database")
    return server.projections, project_id, postgres_module


def test_representation_filters_apply_before_decode_and_after_temporal_selection(projection, monkeypatch):
    store, project_id, module = projection
    layer_id = LayerId(str(uuid4()))
    source = Representation.create(
        project_id=project_id, layer_id=layer_id, name="Images", kind=RepresentationKind.IMAGE
    )
    other = Representation.create(project_id=project_id, layer_id=layer_id, name="Other", kind=RepresentationKind.IMAGE)
    vector = Representation.create(
        project_id=project_id,
        layer_id=layer_id,
        name="CIF",
        kind=RepresentationKind.VECTOR,
        source_image_representation_id=source.id,
    )
    unrelated = replace(vector, id=str(uuid4()), name="Other CIF", source_image_representation_id=other.id)
    binary = Representation.create(
        project_id=project_id,
        layer_id=layer_id,
        name="Binary",
        kind=RepresentationKind.IMAGE,
        purpose=RepresentationPurpose.BINARY,
        source_image_representation_id=source.id,
    )
    at = datetime(2026, 1, 1, tzinfo=UTC)
    save = store._save_typed if isinstance(store, sqlite_module.SQLiteProjectionStore) else store._save
    for item in (source, other, vector, unrelated, binary):
        save("representation", item, recorded_at=at)
    changed = replace(binary, purpose=RepresentationPurpose.CONFIDENCE, revision=2)
    save("representation", changed, recorded_at=at + timedelta(days=1))
    decoded = []
    decode = module.decode_model

    def track(model, payload):
        decoded.append(payload["id"])
        return decode(model, payload)

    monkeypatch.setattr(module, "decode_model", track)
    assert store.list_representations(layer_id, kind="vector", source_image_representation_id=str(source.id)) == (
        vector,
    )
    assert decoded == [str(vector.id)]
    decoded.clear()
    assert store.list_representations(layer_id, kind="image", purpose="binary", as_of=at) == (binary,)
    assert decoded == [str(binary.id)]
    decoded.clear()
    assert store.list_representations(layer_id, purpose="binary", as_of=at + timedelta(days=2)) == ()
    assert decoded == []
    assert store.list_representations(layer_id, purpose="confidence") == (changed,)
    assert {item.id for item in store.list_representations(layer_id, kind="vector")} == {vector.id, unrelated.id}


def test_staged_representation_filters_include_pending_changes(tmp_path):
    project_id, layer_id = ProjectId(str(uuid4())), LayerId(str(uuid4()))
    store = sqlite_module.SQLiteProjectionStore(tmp_path, str(project_id))
    source = str(uuid4())
    binary = Representation.create(
        project_id=project_id,
        layer_id=layer_id,
        name="Binary",
        kind=RepresentationKind.IMAGE,
        purpose=RepresentationPurpose.BINARY,
        source_image_representation_id=source,
    )
    store.save_representation(binary)
    staged = _StagedProjectionStore(store, SimpleNamespace(_pending=[]))
    changed = replace(binary, purpose=RepresentationPurpose.CONFIDENCE)
    staged.save_representation(changed)
    assert staged.list_representations(layer_id, purpose="binary") == ()
    assert staged.list_representations(layer_id, purpose="confidence", source_image_representation_id=source) == (
        changed,
    )


def test_representation_combos_read_images_then_only_vectors_for_selected_image():
    source = SimpleNamespace(
        id="selected",
        name="Selected",
        active=True,
        kind=RepresentationKind.IMAGE,
        purpose=RepresentationPurpose.SOURCE,
        source=None,
    )
    vector = SimpleNamespace(id="vector", name="CIF", active=True, kind=RepresentationKind.VECTOR)
    calls, displayed = [], []

    def read(project, layer, **filters):
        calls.append((project, layer, filters))
        return (source,) if filters["kind"] == RepresentationKind.IMAGE else (vector,)

    controller = LoadRepresentationsMixin()
    controller.service = SimpleNamespace(list_representations=read)
    controller._refresh_matrix = lambda *args: None
    workspace = SimpleNamespace(
        image_representation_combo=SimpleNamespace(currentData=lambda: "selected"),
        vector_representation_combo=SimpleNamespace(currentData=lambda: None),
        set_representations=lambda **kw: displayed.append(kw),
        add_vector_representation_button=SimpleNamespace(setEnabled=lambda value: None),
    )
    controller._load_representations(workspace, "project", "layer")
    assert calls == [
        ("project", "layer", {"kind": RepresentationKind.IMAGE}),
        ("project", "layer", {"kind": RepresentationKind.VECTOR, "source_image_representation_id": "selected"}),
    ]
    assert displayed[0]["vectors"] == [("vector", "CIF")]


def test_project_role_candidates_intentionally_include_nonmembers():
    calls = []
    candidate = object()
    backend = SimpleNamespace(list_principals=lambda *, include_inactive: calls.append(include_inactive) or (candidate,))
    catalog = object.__new__(DualCatalogService)
    catalog._backend = lambda project: backend
    assert catalog.list_role_candidates("project") == (candidate,)
    assert calls == [False]


def test_representation_filters_travel_through_remote_http():
    from fastapi.testclient import TestClient
    from kraken_hub.infrastructure.remote.client import RemoteServerProjectService
    from kraken_server.app import create_app
    from kraken_server.persistent_services_parts.layer_source_scan import _representation_dict
    from kraken_server.services import InMemoryServerServices

    project_id, layer_id = ProjectId(str(uuid4())), LayerId(str(uuid4()))
    source = str(uuid4())
    target = Representation.create(
        project_id=project_id,
        layer_id=layer_id,
        name="Binary",
        kind=RepresentationKind.IMAGE,
        purpose=RepresentationPurpose.BINARY,
        source_image_representation_id=source,
    )
    unrelated = replace(target, id=str(uuid4()), source_image_representation_id=str(uuid4()))
    server = InMemoryServerServices()
    server._projects[str(project_id)] = {"project_id": str(project_id), "name": "Project"}
    server._representations[str(layer_id)] = [_representation_dict(item) for item in (target, unrelated)]
    remote = object.__new__(RemoteServerProjectService)
    requests = []
    with TestClient(create_app(services=server, development=True)) as client:

        def call(method, path):
            requests.append(path)
            response = client.request(method, path, headers={"Authorization": "Bearer developer"})
            assert response.status_code == 200, response.text
            return response.json()

        remote._call = call
        assert remote.list_representations(
            project_id,
            layer_id,
            kind=RepresentationKind.IMAGE,
            purpose=RepresentationPurpose.BINARY,
            source_image_representation_id=source,
        ) == (target,)
        assert len(requests) == 1
        assert "kind=image" in requests[0] and "purpose=binary" in requests[0]
        assert f"source_image_representation_id={source}" in requests[0]
        invalid = client.get(
            requests[0].replace("kind=image", "kind=invalid"), headers={"Authorization": "Bearer developer"}
        )
        assert invalid.status_code == 422
