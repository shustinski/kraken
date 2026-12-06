from uuid import uuid4

from fastapi.testclient import TestClient
from PyQt6.QtWidgets import QInputDialog

from kraken_manager.domain.identity import Principal, ProjectRole, ProjectRoleAssignment
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.services import CommandContext
from tests.test_admin_project_workflows import project
from tests.test_work_plan_board import setup_board, wait_board

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_shared_views_visible_to_project_reader_and_private_for_outsider(database):
    services, accounts, admin, _ = database
    identifier = project(services, admin)["project_id"]
    other = project(services, admin, name="Other")["project_id"]
    other_plan = services.transport_create_work_plan(other, {"title": "Other"}, CommandContext(admin.id, "other", None))
    users = {"owner": admin}
    for name in ("reader", "outsider"):
        account = accounts.create_account(name, name, "password")
        users[name] = Principal.local(subject=name, display_name=name, principal_id=account.account_id)
        services.identities.save(users[name])
    services.identities.assign(ProjectRoleAssignment.create(
        project_id=identifier, principal_id=users["reader"].id, role=ProjectRole.VIEWER, assigned_by=admin.id,
    ))
    client = TestClient(create_app(
        services=services, account_store=accounts,
        session_resolver=lambda token: SessionPrincipal(str(users[token].id), "local", token),
    ))
    base = f"/api/v1/projects/{identifier}/work-views"
    uri = f"{base}/{uuid4()}"
    headers = {"Authorization": "Bearer owner", "Idempotency-Key": "view", "If-Match": "0"}
    filters = {"project_id": identifier, "states": "blocked", "view": "list", "search": "Microscope"}
    wrong = client.put(uri, headers=headers, json={"name": "Review", "filters": filters | {"plan_ids": other_plan["id"]}})
    assert wrong.status_code == 404, wrong.text
    saved = client.put(uri, headers=headers, json={"name": "Review", "filters": filters})
    assert saved.status_code in {200, 201}, saved.text
    for name, status in (("reader", 200), ("outsider", 403)):
        load = client.get(base, headers={"Authorization": f"Bearer {name}"})
        assert load.status_code == status
        if load.status_code == 200:
            assert load.json()["items"][0]["filters"]["search"] == "Microscope"
    denied = client.delete(uri, headers=headers | {"Authorization": "Bearer reader", "If-Match": "1"})
    assert denied.status_code == 403, denied.text


def test_shared_view_actions_use_server_revision_and_restore_list_filter(qtbot, tmp_path, monkeypatch):
    widget, local, _, project_data, *_ = setup_board(qtbot, tmp_path)
    state = {"items": [], "revision": 0}
    monkeypatch.setattr(local, "supports_shared_work_views", lambda _identifier: True, raising=False)
    monkeypatch.setattr(local, "list_shared_work_views", lambda _identifier: state.copy(), raising=False)

    def save(identifier, view_id, payload, *, expected_revision, idempotency_key):
        assert identifier == project_data.id and expected_revision == 0 and idempotency_key
        state.update(items=[{"id": view_id, **payload}], revision=1)

    monkeypatch.setattr(local, "save_shared_work_view", save, raising=False)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: ("Review", True))
    widget.refresh()
    wait_board(qtbot, widget)
    assert widget.shared_views.isVisible()
    widget.tabs.setCurrentWidget(widget.list_view)
    widget.search.setText("microscope")
    widget.shared_views.menu().actions()[1].trigger()
    qtbot.waitUntil(lambda: state["revision"] == 1 and widget._worker is None)
    widget.search.clear()
    widget.tabs.setCurrentIndex(0)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: ("Review", True))
    widget.shared_views.menu().actions()[0].trigger()
    qtbot.waitUntil(lambda: widget._worker is None and widget.tabs.currentWidget() is widget.list_view)
    assert widget.search.text() == "microscope"
    assert widget.work_list.rowCount() == 1
