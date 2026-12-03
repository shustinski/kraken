"""Real PostgreSQL -> authenticated HTTP -> remote structural reads."""

from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from fastapi.testclient import TestClient

from kraken_hub.infrastructure.remote.client import RemoteServerProjectService
from kraken_hub.application.remote_error import RemoteServerError
from kraken_manager.domain.project import StructureState
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.services import CommandContext
from tests.test_admin_project_workflows import project

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_postgres_structural_reads_are_scoped_and_historical(database):
    server, _, owner, _ = database
    created = project(server, owner)
    other = project(server, owner, "Other")
    project_id = created["project_id"]
    layer = server.create_layer(
        project_id, {"name": "M1", "type": "metal"}, CommandContext(str(owner.id), "layer", created["revision"])
    )
    layer_id = layer["layer_id"]
    representation = server.create_representation(
        project_id,
        layer_id,
        {"name": "Images", "kind": "image"},
        CommandContext(str(owner.id), "representation", layer["revision"]),
    )
    representation_id = representation["representation_id"]
    cutoff = datetime.now(UTC)
    server.projections.save_layer(
        replace(server.projections.get_layer(layer_id), state=StructureState.ARCHIVED, revision=100)
    )
    server.projections.save_representation(
        replace(
            server.projections.get_representation(representation_id),
            state=StructureState.ARCHIVED,
            active=False,
            revision=100,
        )
    )

    def forbid(*_args, **_kwargs):
        raise AssertionError("Collection reads are forbidden")

    server.list_layers = server.list_representations = forbid
    server.projections.list_layers = server.projections.list_representations = forbid
    app = create_app(services=server, session_resolver=lambda token: SessionPrincipal(str(owner.id), "local", token))
    remote = object.__new__(RemoteServerProjectService)
    with TestClient(app) as client:

        def call(method, path):
            response = client.request(method, path, headers={"Authorization": "Bearer owner"})
            if response.status_code != 200:
                raise RemoteServerError(response.text, status=response.status_code)
            return response.json()

        remote._call = call
        assert remote.get_layer(project_id, layer_id) is None
        assert remote.get_layer(project_id, layer_id, include_archived=True).state is StructureState.ARCHIVED
        assert remote.get_layer(project_id, layer_id, as_of=cutoff).state is StructureState.ACTIVE
        assert remote.get_layer(other["project_id"], layer_id, include_archived=True) is None
        assert remote.get_representation(project_id, representation_id) is None
        assert (
            remote.get_representation(project_id, representation_id, include_archived=True).state
            is StructureState.ARCHIVED
        )
        assert remote.get_representation(project_id, representation_id, as_of=cutoff).state is StructureState.ACTIVE
        assert (
            remote.get_representation(project_id, representation_id, layer_id=layer_id, as_of=cutoff).state
            is StructureState.ACTIVE
        )
        assert (
            remote.get_representation(project_id, representation_id, layer_id=str(uuid4()), include_archived=True)
            is None
        )
        assert remote.get_representation(other["project_id"], representation_id, include_archived=True) is None
        assert client.get(f"/api/v1/projects/{project_id}/representations/{representation_id}").status_code == 401
