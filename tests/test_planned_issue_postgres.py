"""HTTP issuance of a single planned task using a fixture-owned PostgreSQL schema."""

import pytest
from fastapi.testclient import TestClient

from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_manager.domain.identity import Performer, Principal, ProjectRole, ProjectRoleAssignment
from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.services import CommandContext
from tests.test_admin_project_workflows import project

pytest_plugins = ["tests.test_admin_project_workflows"]


@pytest.mark.parametrize("issuer_role", ["assignment", "responsible"])
def test_assignee_issues_exact_frames_once_through_http(database, monkeypatch, issuer_role):
    monkeypatch.setenv("KRAKEN_PROJECT_ACCESS_MODE", "acl")
    service, _, owner, _ = database
    project_id = project(service, owner)["project_id"]
    worker = Principal.local(subject="worker", display_name="Worker")
    colleague = Principal.local(subject="colleague", display_name="Colleague")
    for person in (worker, colleague):
        service.identities.save(person)
        service.identities.assign(ProjectRoleAssignment.create(
            project_id=project_id, principal_id=person.id, role=ProjectRole.VIEWER, assigned_by=owner.id,
        ))
    service.performer_store = PostgresPerformerStore(service.engine)
    performer = service.performer_store.create(Performer.create(name="Worker", color="#2266AA", principal_id=worker.id))

    recipient = performer if issuer_role == "assignment" else service.performer_store.create(
        Performer.create(name="Recipient", color="#226688")
    )
    assignment = {"assignment": {"performer_id": recipient.id}}
    if issuer_role == "responsible":
        assignment["responsible"] = {"performer_id": performer.id}

    def context(key, revision=None):
        return CommandContext(owner.id, key, revision)

    layer = service.create_layer(project_id, {"name": "M1", "type": "metal", "order": 0},
                                 context("layer", service.get_project(project_id)["revision"]))
    layer_id = layer["layer_id"]
    image = service.create_representation(project_id, layer_id, {"name": "Images", "kind": "image"},
                                          context("images", layer["revision"]))["representation_id"]
    frame = service.projections.get_project(project_id).frame_id_at(2, 1)
    series = service.create_artifact_series(project_id, {
        "series_id": deterministic_frame_series_id(image, frame), "frame_id": frame, "name": "Frame 2",
        "scope": "frame_representation", "layer_id": layer_id, "representation_id": image,
    }, context("frame"))
    service.add_managed_artifact_version(
        project_id, series["id"], {"filename": "2_1.pgm", "media_type": "image/x-portable-graymap"},
        (b"P5\n1 1\n255\n\x10",), context("version", service.artifact_stream_revision(project_id, series["id"])),
    )
    plan = service.transport_create_work_plan(project_id, {"title": "Recovery"}, context("plan"))
    plan = service.transport_mutate_work_plan(project_id, plan["id"], {"operation": "add_item", "arguments": {"item": {
        "title": "Vectorize frame 2", "scope": {"layer_ids": [layer_id], "frame_coordinates": [[2, 1]]},
        **assignment,
    }}}, context("card", plan["revision"]))
    card = plan["items"][0]
    base = f"/api/v1/projects/{project_id}/planned-work/{plan['id']}/{card['id']}"
    payload = {"layer_id": layer_id, "kind": "vectorize", "placement": "server", "transport": "http",
               "image_representation_id": image, "assignee_id": recipient.id, "coordinates": [[2, 1]]}
    actors = {"worker": worker, "colleague": colleague}
    app = create_app(services=service, session_resolver=lambda token: SessionPrincipal(str(actors[token].id), "local", token))
    with TestClient(app) as client:
        def post(action, actor="worker", *, key="issued-card", **changes):
            return client.post(base + "/" + action, json=payload | changes,
                               headers={"Authorization": f"Bearer {actor}", "Idempotency-Key": key})

        for action in ("preflight", "issue"):
            denied = post(action, "colleague")
            assert denied.status_code == 403, denied.text
        wrong_frame = post("preflight", coordinates=[[1, 1]])
        assert wrong_frame.status_code == 422, wrong_frame.text
        assert service.get_work_plan(project_id, plan["id"]) == plan
        check = post("preflight")
        assert check.status_code == 200 and check.json() == {"order": None}, check.text
        issued = post("issue")
        assert issued.status_code == 201, issued.text
        order = issued.json()
        assert post("issue").json() == order
        assert post("preflight").json() == {"order": order}
        assert post("preflight", instructions="Changed after issue").status_code == 409
        assert post("issue", key="second-issuance").status_code == 409
    stored = service.projections.get_work_order(order["id"])
    assert [(cell.x, cell.y) for cell in stored.selection.iter_coordinates()] == [(2, 1)]
    assert stored.created_by == worker.id and stored.assignee_id == recipient.id
    updated = service.get_work_plan(project_id, plan["id"])
    assert updated["revision"] == plan["revision"] + 1
    assert updated["items"][0]["work_order_ids"] == [order["id"]]
    assert updated["items"][0]["state"] == card["state"]
