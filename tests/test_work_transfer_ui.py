from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QDialogButtonBox

from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
from tests.test_work_planning_dialog import click, wait_done
from tests.test_work_planning_integration import setup_project

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_move_in_hub_and_open_original_reference_with_history(qtbot, tmp_path):
    local, principal, project, _, _ = setup_project(tmp_path)
    source = local.create_work_plan(
        project_id=project.id, principal=principal, title="Source", idempotency_key="source",
    )
    target = local.create_work_plan(
        project_id=project.id, principal=principal, title="Target", idempotency_key="target",
    )
    source = local.mutate_work_plan(
        project_id=project.id, principal=principal, plan_id=source.id, operation="add_item",
        arguments={"item": {"title": "Inspect", "description": "Check the mask"}},
        expected_revision=source.revision, idempotency_key="inspect",
    )
    item, = source.items
    before = local.work_plan_analytics(project.id, principal=principal, plan_ids=[source.id])["items"][0]
    window = WorkPlanningDialog(local, principal, project.id, initial_work=(source.id, item.id))
    qtbot.addWidget(window)
    window.show()
    wait_done(qtbot, window)

    def save():
        editor = QApplication.activeModalWidget()
        editor.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()

    QTimer.singleShot(0, save)
    click(qtbot, window, window.transfer_work)
    assert window.plan.id == target.id and window.selected_item() == item
    reopened = WorkPlanningDialog(local, principal, project.id, initial_work=(source.id, item.id))
    qtbot.addWidget(reopened)
    reopened.show()
    wait_done(qtbot, reopened)
    assert reopened.plan.id == target.id and reopened.selected_item() == item
    after = local.work_plan_analytics(project.id, principal=principal, plan_ids=[target.id])["items"][0]
    assert after["first_observed_at"] == before["first_observed_at"]
    assert after["event_ids"][:len(before["event_ids"])] == before["event_ids"]


def test_transfer_http_commits_both_plans_and_resolves_the_original_link(database):
    from fastapi.testclient import TestClient

    from kraken_server.app import SessionPrincipal, create_app
    from kraken_server.services import CommandContext
    from tests.test_admin_project_workflows import project

    services, accounts, admin, _ = database
    pid = project(services, admin)["project_id"]
    source = services.transport_create_work_plan(pid, {"title": "Source"}, CommandContext(admin.id, "source", None))
    target = services.transport_create_work_plan(pid, {"title": "Target"}, CommandContext(admin.id, "target", None))
    source = services.transport_mutate_work_plan(
        pid, source["id"], {"operation": "add_item", "arguments": {"item": {"title": "Check mask"}}},
        CommandContext(admin.id, "work", 0),
    )
    item, = source["items"]
    base = f"/api/v1/projects/{pid}/work-plans/{source['id']}/items/{item['id']}"
    client = TestClient(create_app(
        services=services, account_store=accounts,
        session_resolver=lambda token: SessionPrincipal(str(admin.id), "local", token),
    ))
    headers = {"Authorization": "Bearer owner", "Idempotency-Key": "moved", "If-Match": str(source["revision"])}
    request = {"target_plan_id": target["id"], "target_expected_revision": target["revision"]}
    response = client.post(f"{base}/transfer", headers=headers, json=request)
    assert response.status_code == 200, response.text
    assert response.json()["target"]["items"] == [item]
    assert response.json()["source"]["items"] == []
    assert client.post(f"{base}/transfer", headers=headers, json=request).json() == response.json()
    reference = client.get(f"{base}/reference", headers=headers)
    assert reference.json() == {"project_id": pid, "plan_id": target["id"], "item_id": item["id"]}
