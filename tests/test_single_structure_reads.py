"""Single structural reads remain bounded, scoped, and snapshot aware."""

from datetime import UTC, datetime
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4
from urllib.parse import urlsplit, parse_qs

import pytest
from fastapi.testclient import TestClient
from kraken_hub.composition.catalog import DualCatalogService
from kraken_hub.infrastructure.remote.client import RemoteServerProjectService
from kraken_hub.infrastructure.remote.parts.extract_review_archive import RemoteServerError
from kraken_manager.domain.project import StructureState
from kraken_server.app import create_app
from kraken_server.services import InMemoryServerServices, NotFoundError
from test_server_workspace_inputs_parts.server_layer import _server_layer


def forbidden(*args, **kwargs):
    raise AssertionError("A collection read is forbidden")


@pytest.mark.parametrize("target", ["local", "persistent"])
def test_structural_reads_are_scoped_and_preserve_archive_and_history(tmp_path, target):
    server, local, _, project, layer, _, rep, _ = _server_layer(tmp_path)
    service = local if target == "local" else server
    service.list_layers = service.list_representations = forbidden
    if target == "local":
        actual_layer = service.get_layer(project.id, layer.id)
        actual_rep = service.get_representation(project.id, rep.id, layer_id=layer.id)
        assert actual_layer.id == layer.id and actual_rep.id == rep.id
        assert service.get_layer(project.id, str(uuid4())) is None
        assert service.get_representation(project.id, rep.id, layer_id=str(uuid4())) is None
    else:
        assert service.get_layer(str(project.id), str(layer.id))["layer_id"] == str(layer.id)
        assert service.get_representation(str(project.id), str(rep.id), layer_id=str(layer.id))[
            "representation_id"
        ] == str(rep.id)
        with pytest.raises(NotFoundError):
            service.get_representation(str(project.id), str(rep.id), layer_id=str(uuid4()))
    cutoff = datetime.now(UTC)
    projections = local._projection(project.id)
    projections.save_layer(replace(projections.get_layer(layer.id), state=StructureState.ARCHIVED, revision=100))
    projections.save_representation(
        replace(projections.get_representation(rep.id), state=StructureState.ARCHIVED, active=False, revision=100)
    )
    for name, args in [("layer", (str(project.id), str(layer.id))), ("representation", (str(project.id), str(rep.id)))]:
        read = getattr(service, "get_" + name)
        if target == "local":
            assert read(*args) is None
            assert read(*args, include_archived=True).state is StructureState.ARCHIVED
            assert read(*args, as_of=cutoff).state is StructureState.ACTIVE
        else:
            with pytest.raises(NotFoundError):
                read(*args)
            assert read(*args, include_archived=True)["state"] == "archived"
            assert read(*args, as_of=cutoff)["state"] == "active"


def test_facade_routes_single_reads_without_listing():
    catalog = object.__new__(DualCatalogService)
    calls = []
    backend = SimpleNamespace(
        get_layer=lambda *args, **kwargs: calls.append(("layer", args, kwargs)) or "layer",
        get_representation=lambda *args, **kwargs: calls.append(("representation", args, kwargs)) or "representation",
    )
    catalog._remote_ids = {"p"}
    catalog.local = SimpleNamespace()
    catalog.remote = backend
    cutoff = datetime.now(UTC)
    assert catalog.get_layer("p", "l", include_archived=True, as_of=cutoff) == "layer"
    assert catalog.get_representation("p", "r", layer_id="l", include_archived=True, as_of=cutoff) == "representation"
    assert calls == [
        ("layer", ("p", "l"), dict(include_archived=True, as_of=cutoff)),
        ("representation", ("p", "r"), dict(layer_id="l", include_archived=True, as_of=cutoff)),
    ]


@pytest.mark.parametrize("kind", ["layer", "representation"])
def test_remote_single_read_uses_one_scoped_request_and_preserves_errors(kind):
    remote = object.__new__(RemoteServerProjectService)
    calls = []
    project_id, layer_id, representation_id = (str(uuid4()) for _ in range(3))
    payload = dict(layer_id=layer_id, representation_id=representation_id, name="Name", kind="image", type="metal")
    remote._call = lambda method, path: calls.append((method, path)) or payload
    cutoff = datetime.now(UTC)
    args = (project_id, layer_id) if kind == "layer" else (project_id, representation_id)
    read = getattr(remote, "get_" + kind)
    result = read(
        *args, include_archived=True, as_of=cutoff, **({"layer_id": layer_id} if kind == "representation" else {})
    )
    assert str(result.id) == (layer_id if kind == "layer" else representation_id)
    assert len(calls) == 1 and calls[0][0] == "GET"
    assert urlsplit(calls[0][1]).path == f"/api/v1/projects/{project_id}/layers/{layer_id}" + (
        "" if kind == "layer" else f"/representations/{representation_id}"
    )
    assert parse_qs(urlsplit(calls[0][1]).query) == {"include_archived": ["true"], "as_of": [cutoff.isoformat()]}
    for status in (404, 403):

        def fail(*_args):
            raise RemoteServerError("failed", status=status)

        remote._call = fail
        if status == 404:
            assert read(*args) is None
        else:
            with pytest.raises(RemoteServerError):
                read(*args)


def test_http_single_reads_enforce_project_access_and_membership():
    backend = InMemoryServerServices()
    client = TestClient(create_app(services=backend, development=True))
    headers = {"Authorization": "Bearer developer"}
    project = client.post(
        "/api/v1/projects",
        headers={**headers, "Idempotency-Key": "project"},
        json=dict(name="Project", width=2, height=2, orientation="y_down"),
    ).json()
    p = project["project_id"]
    layer = client.post(
        f"/api/v1/projects/{p}/layers",
        headers={**headers, "Idempotency-Key": "layer", "If-Match": str(project["revision"])},
        json=dict(name="Layer", type="metal"),
    ).json()
    layer_id = layer["layer_id"]
    backend.list_layers = backend.list_representations = forbidden
    path = f"/api/v1/projects/{p}/layers/{layer_id}"
    assert client.get(path).status_code == 401
    assert client.get(path, headers=headers).json()["layer_id"] == layer_id
    assert client.get(f"/api/v1/projects/{p}/layers/{uuid4()}", headers=headers).status_code == 404
    backend._representations[layer_id] = [
        dict(representation_id="r", layer_id=layer_id, project_id=p, state="active", name="Image")
    ]
    assert client.get(path + "/representations/r", headers=headers).json()["representation_id"] == "r"
    assert client.get(f"/api/v1/projects/{p}/layers/{uuid4()}/representations/r", headers=headers).status_code == 404
    backend._representations[layer_id][0]["state"] = "archived"
    assert client.get(path + "/representations/r", headers=headers).status_code == 404
    assert client.get(path + "/representations/r?include_archived=true", headers=headers).status_code == 200


@pytest.mark.parametrize("backend", ["local", "remote"])
def test_companion_catalog_reads_only_referenced_images(backend):
    from kraken_hub.composition.parts.issue_work import IssueWorkMixin as Local
    from kraken_hub.infrastructure.remote.parts.issue_work import IssueWorkMixin as Remote
    from kraken_manager.domain.layer_board import ASSIGNMENT_ACTION
    from kraken_manager.domain.project import RepresentationKind

    service = (Local if backend == "local" else Remote)()
    service.list_layers = service.list_representations = forbidden
    service.history = lambda *_args, **_kwargs: [
        SimpleNamespace(
            payload={
                "action": ASSIGNMENT_ACTION,
                "node_id": "vector",
                "parameters": {
                    "image_representation_ids": ["image", "companion"],
                    "vector_representation_ids": ["vector"],
                },
            }
        )
    ]
    calls = []
    service.get_representation = lambda _p, identifier: (
        calls.append(("representation", identifier))
        or SimpleNamespace(
            id=identifier,
            layer_id="layer",
            name=identifier,
            kind=RepresentationKind.IMAGE,
        )
    )
    service.get_layer = lambda _p, identifier: calls.append(("layer", identifier)) or SimpleNamespace(name="M1")
    plan = service._review_companion_plan("project", "vector", "image")
    assert len(plan) == 1 and plan[0][1] == "companion"
    assert calls == [("representation", "image"), ("layer", "layer"), ("representation", "companion")]


def test_board_resolves_parent_layer_without_enumerating_catalogs():
    from kraken_hub.presentation.qt.parts.layer_board_actions import LayerBoardActionsMixin

    controller = LayerBoardActionsMixin()
    controller._project_id = "project"
    calls = []
    controller.service = SimpleNamespace(
        list_layers=forbidden,
        list_representations=forbidden,
        get_representation=lambda project, identifier: (
            calls.append((project, identifier)) or SimpleNamespace(layer_id="layer")
        ),
        get_layer=lambda project, identifier: calls.append((project, identifier)) or SimpleNamespace(id="layer"),
    )
    assert controller._layer_id_for_representation("representation") == "layer"
    assert calls == [("project", "representation"), ("project", "layer")]
