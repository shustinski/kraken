"""Real Qt viewing flow on local stores, plus real PostgreSQL HTTP authorization."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

from PIL import Image
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import QApplication, QDialog, QGraphicsView, QLabel, QPushButton

from kraken_hub.presentation.qt.department_panel import DepartmentPanel
from kraken_hub.presentation.qt.work_frame_viewer import open_work_frames
from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
from kraken_manager.application.department_work import DepartmentWork
from kraken_manager.application.work_plan_analytics import WorkPlanAnalytics
from kraken_manager.domain.identity import Performer, Principal
from kraken_manager.domain.project import RepresentationKind
from kraken_manager.infrastructure.filesystem import FilesystemEventStore
from kraken_manager.infrastructure.work_plan_reports import project_events
from tests.test_work_planning_dialog import click, wait_done
from tests.test_work_planning_integration import setup_project

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_personal_department_card_real_images_confirmation_and_issuer_refresh(qtbot, tmp_path):
    service, issuer, project, layer, performer = setup_project(tmp_path)
    actor = Principal.local(subject="viewer", display_name="Viewer")
    service.identities.save(actor)
    performer = service.performers.update(replace(performer, principal_id=actor.id))
    images = service.create_representation(
        principal=issuer,
        project=project,
        layer=layer,
        name="Originals",
        kind=RepresentationKind.IMAGE,
        active=True,
        idempotency_key="images",
    )
    sources = tmp_path / "images"
    sources.mkdir()
    for x, color in ((1, "red"), (2, "blue")):
        Image.new("RGB", (80, 60), color).save(sources / f"{x}_1.png")
    service.commit_managed_import(
        principal=issuer,
        project=service.get_project(project.id),
        layer=service.list_layers(project.id)[0],
        representation=images,
        plan=service.plan_import_directory(project=project, directory=sources),
        idempotency_key="import",
    )
    plan = service.create_work_plan(
        project_id=project.id, title="View assignment", principal=issuer, idempotency_key="plan"
    )
    for operation, arguments in (
        (
            "add_item",
            {
                "item": {
                    "title": "View assigned frames",
                    "assignment": {"performer_id": performer.id},
                    "scope": {"layer_ids": [layer.id], "frame_coordinates": [[2, 1], [1, 1]]},
                    "criteria": [{"description": "Frames viewed", "requires_evidence": False}],
                }
            },
        ),
        ("transition", {"state": "active"}),
    ):
        plan = service.mutate_work_plan(
            project_id=project.id,
            plan_id=plan.id,
            principal=issuer,
            expected_revision=plan.revision,
            operation=operation,
            arguments=arguments,
            idempotency_key=str(uuid4()),
        )
    department = DepartmentWork(FilesystemEventStore(tmp_path / "department", DepartmentWork.scope_id))
    department.set_member(performer.id, True, actor=issuer, at=datetime.now(UTC) - timedelta(minutes=1))

    def personal_tasks():
        now = datetime.now(UTC)
        events = FilesystemEventStore(service.catalog_root, project.id)
        items = WorkPlanAnalytics.report(project_events(events, project.id), project_id=project.id, as_of=now)["items"]
        return department.timeline(
            (performer,),
            [(project.id, project.name, item) for item in items],
            start=now - timedelta(days=1),
            end=now + timedelta(days=1),
            now=now,
        )["tasks"]

    # This local adapter supplies production department analytics without requiring a network server.
    panel = DepartmentPanel(SimpleNamespace(department_my_tasks=personal_tasks), set(), personal=True)
    qtbot.addWidget(panel)
    panel.show()
    panel.refresh()
    qtbot.waitUntil(lambda: panel._worker is None and panel.tasks.count() == 1)
    panel.tasks.setCurrentRow(0)
    assert panel.project_button.isVisible()
    dialogs, errors, captions = [], [], []

    def open_card(project_id, plan_id, item_id):
        controller = SimpleNamespace(service=service, shell=panel, _error=errors.append)
        dialog = WorkPlanningDialog(
            service,
            actor,
            project_id,
            initial_work=(plan_id, item_id),
            open_work_frames=lambda pid, scope: open_work_frames(controller, pid, scope),
            language="English",
        )
        dialogs.append(dialog)
        qtbot.addWidget(dialog)
        dialog.show()

    panel.projectWorkRequested.connect(open_card)
    qtbot.mouseClick(panel.project_button, Qt.MouseButton.LeftButton)
    assert len(dialogs) == 1
    dialog = dialogs[0]
    wait_done(qtbot, dialog)
    assert dialog.selected_item().id == plan.items[0].id
    assert dialog.grab().save(str(tmp_path / "task-card-before.png"))

    def visit_images():
        viewer = next(
            (
                w
                for w in QApplication.topLevelWidgets()
                if isinstance(w, QDialog)
                and w.windowTitle() == "Кадры задачи"
                and w.isVisible()
                and w.findChild(QGraphicsView)
            ),
            None,
        )
        if viewer is None:
            QTimer.singleShot(20, visit_images)
            return
        try:
            captions.append(viewer.findChild(QLabel, "workFramePosition").text())
            assert viewer.findChild(QGraphicsView).scene().items()
            assert viewer.grab().save(str(tmp_path / "frame-viewer.png"))
            next(b for b in viewer.findChildren(QPushButton) if b.text() == "Следующий").click()
            captions.append(viewer.findChild(QLabel, "workFramePosition").text())
        finally:
            viewer.accept()

    QTimer.singleShot(20, visit_images)
    click(qtbot, dialog, dialog.view_frames_button)
    assert not errors
    assert captions == ["Кадр 2, 1 · 1 из 2", "Кадр 1, 1 · 2 из 2"]
    click(qtbot, dialog, dialog.confirm_viewed_button)
    assert dialog.selected_item().state == "accepted", dialog.status.text()
    assert dialog.grab().save(str(tmp_path / "task-card-completed.png"))
    issuer_card = WorkPlanningDialog(
        service, issuer, project.id, initial_work=(plan.id, plan.items[0].id), language="English"
    )
    qtbot.addWidget(issuer_card)
    issuer_card.show()
    wait_done(qtbot, issuer_card)
    assert issuer_card.selected_item().state == "accepted"
    assert issuer_card.selected_item().criteria[0].reviewed_by == actor.id
    assert issuer_card.selected_item().criteria[0].evidence_version_ids == ()
    panel.refresh()
    qtbot.waitUntil(lambda: panel._worker is None)
    assert panel.report["tasks"][0]["state"] == "accepted"


def test_postgres_http_assigned_performer_confirms_viewed_and_issuer_sees_result(database):
    from fastapi.testclient import TestClient
    from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
    from kraken_server.app import SessionPrincipal, create_app
    from kraken_server.services import CommandContext
    from tests.test_admin_project_workflows import project as create_project

    services, accounts, issuer, _ = database
    account = accounts.create_account("viewer", "Viewer", "password")
    actor = Principal.local(subject="viewer", display_name="Viewer", principal_id=account.account_id)
    services.identities.save(actor)
    services.performer_store = PostgresPerformerStore(services.engine)
    performer = services.performer_store.create(Performer.create(name="Viewer", color="#112233", principal_id=actor.id))
    project = create_project(services, issuer)
    project_id = project["project_id"]
    layer = services.create_layer(
        project_id, {"name": "M1", "type": "metal", "order": 0}, CommandContext(issuer.id, "layer", project["revision"])
    )
    plan = services.transport_create_work_plan(
        project_id, {"title": "Viewing"}, CommandContext(issuer.id, "plan", None)
    )
    for operation, arguments in (
        (
            "add_item",
            {
                "item": {
                    "title": "View",
                    "assignment": {"performer_id": performer.id},
                    "scope": {"layer_ids": [layer["layer_id"]], "frame_coordinates": [[1, 1]]},
                    "criteria": [{"description": "Viewed", "requires_evidence": False}],
                }
            },
        ),
        ("transition", {"state": "active"}),
    ):
        plan = services.transport_mutate_work_plan(
            project_id,
            plan["id"],
            {"operation": operation, "arguments": arguments},
            CommandContext(issuer.id, str(uuid4()), plan["revision"]),
        )
    app = create_app(
        services=services,
        account_store=accounts,
        session_resolver=lambda token: SessionPrincipal(
            str(actor.id if token == "worker" else issuer.id), "local", token
        ),
    )
    with TestClient(app) as client:
        path = f"/api/v1/projects/{project_id}/work-plans/{plan['id']}"
        headers = {"Authorization": "Bearer worker", "Idempotency-Key": "confirm", "If-Match": str(plan["revision"])}
        body = {"operation": "confirm_viewed", "arguments": {"item_id": plan["items"][0]["id"]}}
        response = client.post(path + "/commands", headers=headers, json=body)
        assert response.status_code == 200, response.text
        assert client.post(path + "/commands", headers=headers, json=body).json() == response.json()
        result = client.get(path, headers={"Authorization": "Bearer issuer"})
        assert result.status_code == 200, result.text
        item = result.json()["items"][0]
        assert item["state"] == "accepted"
        assert item["criteria"][0]["reviewed_by"] == actor.id
        assert item["criteria"][0]["evidence_version_ids"] == []
