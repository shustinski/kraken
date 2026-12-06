from uuid import uuid4

from fastapi.testclient import TestClient

from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.workflows import PluginJob, PluginJobState
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.services import CommandContext
from tests.test_admin_project_workflows import project

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_failed_computation_creates_one_linked_defect_from_http(database):
    services, accounts, owner, _ = database
    created = project(services, owner)
    project_id = created["project_id"]
    layer = services.create_layer(
        project_id, {"name": "M1", "type": "metal", "order": 0},
        CommandContext(owner.id, "layer", created["revision"]),
    )
    plan = services.transport_create_work_plan(project_id, {"title": "Ошибка"}, CommandContext(owner.id, "plan", None))
    job = PluginJob.create(
        project_id=project_id, layer_id=layer["layer_id"], target_representation_id=str(uuid4()),
        actor_principal_id=owner.id, capability="frames.binary-segment.v1", selection=FrameSelectionV1.rectangle(2, 1, 2, 1),
    ).transition(PluginJobState.FAILED, error="Sensitive details from the original execution")
    services.projections.save_plugin_job(job)
    client = TestClient(create_app(
        services=services, account_store=accounts,
        session_resolver=lambda token: SessionPrincipal(str(owner.id), "local", token),
    ))
    url = f"/api/v1/projects/{project_id}/work-plans/{plan['id']}/commands"
    payload = {"operation": "add_failed_job", "arguments": {"job_id": job.id, "title": "Проверить сбой"}}
    headers = {"Authorization": "Bearer owner", "Idempotency-Key": "failed-create", "If-Match": "0"}
    response = client.post(url, json=payload, headers=headers)
    assert response.status_code == 200, response.text
    created_work, = response.json()["items"]
    assert created_work["kind"] == "defect"
    assert created_work["plugin_job_ids"] == [job.id]
    project_data = services.projections.get_project(project_id)
    assert created_work["scope"]["frame_ids"] == [project_data.frame_id_at(2, 1)]
    assert "Sensitive details" not in response.text
    assert client.post(url, json=payload, headers=headers).json() == response.json()
    duplicate = client.post(url, json=payload, headers=headers | {"Idempotency-Key": "second-request", "If-Match": "1"})
    assert duplicate.json() == response.json()
    foreign = client.post(url, json=payload | {"arguments": {"job_id": str(uuid4()), "title": "Прочее"}},
                          headers=headers | {"Idempotency-Key": "missing-job", "If-Match": "1"})
    assert foreign.status_code == 404
    large = PluginJob.create(
        project_id=project_id, layer_id=layer["layer_id"], target_representation_id=str(uuid4()),
        actor_principal_id=owner.id, capability="frames.binary-segment.v1",
        selection=FrameSelectionV1.rectangle(1, 1, 101, 100),
    ).transition(PluginJobState.FAILED, error="Oversized scope")
    services.projections.save_plugin_job(large)
    refused = client.post(
        url, json=payload | {"arguments": {"job_id": large.id, "title": "Требуется разбиение"}},
        headers=headers | {"Idempotency-Key": "oversized", "If-Match": "1"},
    )
    assert refused.status_code == 422 and "10 000" in refused.text
    assert services.get_work_plan(project_id, plan["id"]) == response.json()
