"""Card assignee exports a signed external review through the HTTP client and real PostgreSQL."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteServerProjectService
from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_manager.domain.identity import Performer, Principal, ProjectRole, ProjectRoleAssignment
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
from kraken_manager.infrastructure.review.crypto import Ed25519KeyPair, verify
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.persistent_services import PostgresServerServices
from kraken_server.services import CommandContext
from tests.test_admin_project_workflows import project

pytest_plugins = ["tests.test_admin_project_workflows"]


class _Http:
    def __init__(self, client):
        self.client = client
        self.interrupt_registration = True
        self.download_count = 0

    def request(self, method, path, *, token, headers, payload=None, timeout=None):
        if self.interrupt_registration and path.endswith("/issue"):
            self.interrupt_registration = False
            raise OSError("USB ready; registration interrupted")
        response = self.client.request(method, path, json=payload, headers={"Authorization": "Bearer " + token, **headers})
        assert response.is_success, (method, path, response.status_code, response.text)
        return response.json()

    def download(self, path, *, token, headers, destination, method, timeout=None):
        self.download_count += 1
        response = self.client.request(method, path, headers={"Authorization": "Bearer " + token, **headers})
        assert response.is_success, (path, response.status_code, response.text)
        with destination.open("xb") as stream:
            stream.write(response.content)

    def iter_bytes(self, path, *, token):
        response = self.client.get(path, headers={"Authorization": "Bearer " + token})
        assert response.is_success, (path, response.status_code, response.text)
        yield response.content


def test_card_assignee_exports_signed_external_review_and_replays_once(database, tmp_path, monkeypatch):
    monkeypatch.setenv("KRAKEN_PROJECT_ACCESS_MODE", "acl")
    original, _, owner, _ = database
    key = Ed25519KeyPair.generate()
    performers = PostgresPerformerStore(original.engine)
    service = PostgresServerServices(
        original.engine, original.uow_factory, profiles=original.profiles, performer_store=performers,
        review_key_pair=key, workspace_files=original.workspace_files,
        source_root=original.source_root, derived_root=original.derived_root,
    )
    pid = project(service, owner)["project_id"]
    worker = Principal.local(subject="review-worker", display_name="Review worker")
    service.identities.save(worker)
    service.identities.assign(ProjectRoleAssignment.create(
        project_id=pid, principal_id=worker.id, role=ProjectRole.VIEWER, assigned_by=owner.id,
    ))
    performer = performers.create(Performer.create(name="Review worker", color="#336699", principal_id=worker.id))

    def context(operation, revision=None):
        return CommandContext(owner.id, operation, revision)

    layer = service.create_layer(pid, {"name": "M1", "type": "metal", "order": 0},
                                 context("layer", service.get_project(pid)["revision"]))
    lid = layer["layer_id"]
    image = service.create_representation(pid, lid, {"name": "Images", "kind": "image", "active": True},
                                          context("image", layer["revision"]))["representation_id"]
    vector = service.create_representation(pid, lid, {
        "name": "CIF", "kind": "vector", "active": True, "source_image_representation_id": image,
    }, context("vector", service.projections.get_layer(lid).revision))["representation_id"]
    cells = ((2, 1), (1, 2))
    for x, y in cells:
        frame = service.projections.get_project(pid).frame_id_at(x, y)
        for rep, ext, data in ((image, "pgm", b"P5\n1 1\n255\n\x10"), (vector, "cif", b"DS 1 1 1;\nDF;\nE\n")):
            series_id = deterministic_frame_series_id(rep, frame)
            name = f"{x}_{y}.{ext}"
            service.create_artifact_series(pid, {
                "series_id": series_id, "frame_id": frame, "name": name,
                "scope": "frame_representation", "layer_id": lid, "representation_id": rep,
            }, context("series-" + name))
            service.add_managed_artifact_version(pid, series_id, {
                "filename": name, "parameters": {"x": x, "y": y}, "media_type": "application/octet-stream",
            }, (data,), context("version-" + name, service.artifact_stream_revision(pid, series_id)))

    plan = service.transport_create_work_plan(pid, {"title": "Review"}, context("plan"))
    plan = service.transport_mutate_work_plan(pid, plan["id"], {"operation": "add_item", "arguments": {"item": {
        "title": "Review two frames", "scope": {"layer_ids": [lid], "frame_coordinates": cells},
        "assignment": {"performer_id": performer.id},
    }}}, context("card", plan["revision"]))
    ref = WorkReference(pid, plan["id"], plan["items"][0]["id"])
    usb = tmp_path / "removable-drive"
    usb.mkdir()
    app = create_app(services=service, session_resolver=lambda token: SessionPrincipal(str(worker.id), "local", token))
    with TestClient(app) as client:
        http = _Http(client)
        remote = RemoteServerProjectService("http://testserver", auth=RemoteAuth("worker", worker),
                                            http=http, data_dir=tmp_path / "client")
        options = dict(
            principal=worker, project_id=pid, layer_id=lid, kind="vector_review", placement="external",
            assignee_id=performer.id, coordinates=cells, image_representation_id=image, vector_representation_id=vector,
            destination_parent=usb, idempotency_key=f"issue-work:{ref.item_id}", work_reference=ref,
            companion_representations=(("Дополнительный слой", image),),
        )
        with pytest.raises(OSError, match="registration interrupted"):
            remote.issue_work(**options)
        assert not service.get_work_plan(pid, ref.plan_id)["items"][0]["work_order_ids"]
        remote = RemoteServerProjectService("http://testserver", auth=RemoteAuth("worker", worker),
                                            http=http, data_dir=tmp_path / "client")
        order = remote.issue_work(**options)
        assert remote.issue_work(**options) == order
        assert http.download_count == 1

    package = Path(order.destination)
    assert list(usb.iterdir()) == [package]
    assert verify((package / "kraken-review.json").read_bytes(),
                  (package / "kraken-review.sig").read_text("ascii").strip(), key.public_key)
    assert len(list((package / "vectors").glob("*.cif"))) == 2
    assert len(list((package / "слои").rglob("*.pgm"))) == 2
    assert {(cell.x, cell.y) for cell in order.selection.iter_coordinates()} == set(cells)
    assert order.created_by == worker.id and order.assignee_id == performer.id
    assert service.projections.get_review_batch(order.related_batch_id).state.value == "issued"
    assert service.get_work_plan(pid, ref.plan_id)["items"][0]["work_order_ids"] == [order.id]
