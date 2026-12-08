"""Persist checked-frame reports through the real HTTP client and PostgreSQL."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteServerProjectService
from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_manager.domain.identity import Performer, Principal, ProjectRole, ProjectRoleAssignment
from kraken_manager.infrastructure.filesystem._codec import decode_model
from kraken_manager.domain.work_orders import WorkOrder
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
from kraken_manager.infrastructure.review.crypto import Ed25519KeyPair
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.persistent_services import PostgresServerServices
from kraken_server.services import CommandContext
from tests.test_admin_project_workflows import project

pytest_plugins = ["tests.test_admin_project_workflows"]


@pytest.mark.parametrize("self_issued", [False, True])
def test_remote_issuer_sees_checked_count_and_cancel_preserves_it(database, monkeypatch, tmp_path, self_issued):
    monkeypatch.setenv("KRAKEN_PROJECT_ACCESS_MODE", "acl")
    original, _, owner, _ = database
    performers = PostgresPerformerStore(original.engine)
    service = PostgresServerServices(
        original.engine, original.uow_factory, profiles=original.profiles, performer_store=performers,
        review_key_pair=Ed25519KeyPair.generate(), workspace_files=original.workspace_files,
        source_root=original.source_root, derived_root=original.derived_root,
    )
    pid = project(service, owner)["project_id"]
    worker = Principal.local(subject="checker", display_name="Checker")
    service.identities.save(worker)
    service.identities.assign(ProjectRoleAssignment.create(
        project_id=pid, principal_id=worker.id, role=ProjectRole.VIEWER, assigned_by=owner.id,
    ))
    performer = performers.create(Performer.create(name="Checker", color="#336699", principal_id=worker.id))

    def context(key, revision=None):
        return CommandContext(owner.id, key, revision)

    layer = service.create_layer(pid, {"name": "M1", "type": "metal", "order": 0},
                                 context("layer", service.get_project(pid)["revision"]))
    lid = layer["layer_id"]
    image = service.create_representation(pid, lid, {"name": "Images", "kind": "image", "active": True},
                                          context("image", layer["revision"]))["representation_id"]
    vector = service.create_representation(pid, lid, {
        "name": "CIF", "kind": "vector", "active": True, "source_image_representation_id": image,
    }, context("vector", service.projections.get_layer(lid).revision))["representation_id"]
    cells = ((1, 1), (2, 1))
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
    issue_options = {}
    issuer = worker if self_issued else owner
    if self_issued:
        plan = service.transport_create_work_plan(pid, {"title": "Review"}, context("plan"))
        plan = service.transport_mutate_work_plan(pid, plan["id"], {"operation": "add_item", "arguments": {"item": {
            "title": "Review two frames", "scope": {"layer_ids": [lid], "frame_coordinates": cells},
            "assignment": {"performer_id": performer.id},
        }}}, context("card", plan["revision"]))
        issue_options["work_reference"] = WorkReference(pid, plan["id"], plan["items"][0]["id"])
    issued = service.issue_work_order(pid, {
        "layer_id": lid, "kind": "vector_review", "placement": "server", "assignee_id": performer.id,
        "coordinates": [list(cell) for cell in cells], "image_representation_id": image, "vector_representation_id": vector,
    }, CommandContext(issuer.id, "issue", None), **issue_options)
    order = decode_model(WorkOrder, issued)
    actors = {"owner": owner, "worker": worker}
    app = create_app(services=service, session_resolver=lambda token: SessionPrincipal(str(actors[token].id), "local", token))
    with TestClient(app) as client:
        calls = []

        def remote_for(actor):
            remote = object.__new__(RemoteServerProjectService)
            remote.auth = RemoteAuth(actor, actors[actor])

            def call(method, path, *, payload=None, idempotency_key=None, if_match=None):
                headers = {"Authorization": f"Bearer {actor}"}
                if idempotency_key:
                    headers["Idempotency-Key"] = idempotency_key
                if if_match is not None:
                    headers["If-Match"] = str(if_match)
                response = client.request(method, path, json=payload, headers=headers)
                calls.append(f"{method} {path} => {response.status_code}")
                response.raise_for_status()
                return response.json()

            remote._call = call
            return remote

        worker_remote = remote_for("worker")
        issuer_remote = worker_remote if self_issued else remote_for("owner")
        changed = worker_remote.report_work_progress(order, checked_frame_count=1, principal=worker, idempotency_key="progress")
        assert changed.checked_frame_count == 1
        assert worker_remote.report_work_progress(order, checked_frame_count=1, principal=worker, idempotency_key="progress") == changed
        projects = (service.projections.get_project(pid),)
        visible = issuer_remote.work_orders(projects=projects, assignee_ids=(), created_by_ids=(issuer.id,))
        assert visible == (changed,)
        assert worker_remote.work_orders(projects=projects, assignee_ids=(performer.id,), created_by_ids=(worker.id,)) == (changed,)
        for actor, count, revision, expected in (("owner", 2, changed.revision, 403), ("worker", 3, changed.revision, 422),
                                                 ("worker", True, changed.revision, 422), ("worker", 2, 0, 409)):
            response = client.post(f"/api/v1/projects/{pid}/work-orders/{order.id}/progress",
                                   json={"checked_frame_count": count}, headers={
                                       "Authorization": f"Bearer {actor}", "Idempotency-Key": f"bad-{actor}-{count}-{revision}",
                                       "If-Match": str(revision),
                                   })
            assert response.status_code == expected, response.text
        cancelled = issuer_remote.cancel_work_order(changed, principal=issuer, idempotency_key="cancel")
        assert cancelled.state.value == "cancelled" and cancelled.checked_frame_count == 1
        assert service.projections.get_review_batch(order.related_batch_id).state.value == "cancelled"
        assert issuer_remote.cancel_work_order(changed, principal=issuer, idempotency_key="cancel") == cancelled
        assert issuer_remote.work_orders(projects=projects, created_by_ids=(issuer.id,)) == (cancelled,)
    evidence = Path(".omo/evidence/issued-work-progress")
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / f"http-postgres-self-issued-{self_issued}.txt").write_text(
        "\n".join(calls) + "\nchecked=1/2; cancelled; linked_batch=cancelled\n", encoding="utf-8",
    )
