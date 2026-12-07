"""Exercise the profile through the desktop entry points and persisted project data."""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import QLabel
from pathlib import Path

from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_manager.presentation.qt import ProjectManagerShell
from tests.test_work_orders import _project_with_frames, _service

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_personal_profile_in_hub_loads_real_work_and_opens_its_layer(tmp_path, qtbot):
    service = _service(tmp_path)
    session, _, project, layer, images, _ = _project_with_frames(service, tmp_path / "frames")
    from kraken_manager.application.performers import ensure_linked_performer

    performer = ensure_linked_performer(session.principal, service.performers)
    order = service.issue_work(
        principal=session.principal,
        project_id=project.id,
        layer_id=layer.id,
        kind="vectorize",
        placement="server",
        assignee_id=performer.id,
        coordinates=((1, 1),),
        image_representation_id=str(images.id),
        transport="http",
        idempotency_key="profile-order",
    )
    shell = ProjectManagerShell()
    qtbot.addWidget(shell)
    font = Path("C:/Windows/Fonts/segoeui.ttf")
    if font.is_file():
        QFontDatabase.addApplicationFont(str(font))
        shell.setFont(QFont("Segoe UI", 10))
    controller = DesktopController(shell, service, session)
    shell.set_session_summary(session.principal.display_name)
    shell.show()
    page = controller.profile_page
    qtbot.mouseClick(shell.rail_actions["profile"], Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: page._worker is None, timeout=10000)
    assert shell.current_page_key() == "profile"
    assert not page.status.isVisible(), page.status.text()
    assert any(label.text() == session.principal.display_name for label in page.findChildren(QLabel))
    projects = page.sections["projects"]
    assert projects.model.rows[0]["id"] == str(project.id)
    assert projects.details.text().startswith("Доступные действия")
    assert shell.grab().save(str(tmp_path / "profile-projects.png"))
    for key in ("assigned", "issued"):
        assert order.id in {row["target_id"] for row in page.sections[key].model.rows}
    recent = page.sections["recent"]
    assert len(recent.model.rows) == 5
    assert recent.model.rows[0]["target_id"] == order.id
    page.tabs.setCurrentWidget(recent)
    assert shell.grab().save(str(tmp_path / "profile-history.png"))
    # The navigation opens a real modal properties card. Dismiss it via its
    # own close button after recording which task was opened.
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    observed = []

    def close_card():
        dialog = QApplication.activeModalWidget()
        if dialog:
            observed.append(dialog.windowTitle())
            dialog.accept()

    QTimer.singleShot(150, close_card)
    qtbot.mouseClick(recent.open_button, Qt.MouseButton.LeftButton)
    assert observed
    assert controller._project_id == str(project.id)
    assert controller._workspace._selected_layer_id == str(layer.id)
    shell.findChild(QLabel, "sessionSummary").linkActivated.emit("profile")
    qtbot.waitUntil(lambda: page._worker is None, timeout=10000)
    assert shell.current_page_key() == "profile"
    controller._agent_timer.stop()
    controller._sync_timer.stop()
    shell.close_guard = None


def test_server_profile_shows_own_directory_work_and_opens_department_card(database, tmp_path, qtbot):
    from kraken_hub.composition.catalog import DualCatalogService
    from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteServerProjectService
    from kraken_manager.domain.identity import Performer, Principal, ProjectRole, ProjectRoleAssignment
    from kraken_manager.infrastructure.postgres.performer_store import PostgresPerformerStore
    from kraken_server.app import SessionPrincipal, create_app
    from kraken_server.services import CommandContext
    from tests.test_admin_project_workflows import project
    from tests.test_compute_pool_http import serving

    services, accounts, owner, _ = database
    services.accounts = accounts
    services.performer_store = PostgresPerformerStore(services.engine)
    actor = Principal.ldap(subject="irina", login="irina", display_name="Ирина", issuer="ldap://lab")
    services.identities.save(actor, directory_affiliations=("Лаборатория", ("Контроль качества",)))
    performer = services.performer_store.create(Performer.create(name="Ирина", color="#335566", principal_id=actor.id))
    granted = project(services, owner, "Общий проект")["project_id"]
    project(services, owner, "Закрытый проект")
    services.identities.assign(
        ProjectRoleAssignment.create(
            project_id=granted,
            principal_id=actor.id,
            role=ProjectRole.VIEWER,
            assigned_by=owner.id,
        )
    )
    services.department_set_member(owner.id, performer.id, True)
    task = services.department_add_task(
        {"title": "Проверить контуры", "performer_id": performer.id}, CommandContext(owner.id, "issue-to-irina", None)
    )
    app = create_app(
        services=services,
        account_store=accounts,
        project_access_mode="acl",
        session_resolver=lambda t: SessionPrincipal(actor.id, "ldap", "irina") if t == "user" else None,
    )
    local = _service(tmp_path / "local")
    session = local.create_initial_account("local", "Локальный пользователь", "")
    with serving(app) as url:
        remote = RemoteServerProjectService(url, auth=RemoteAuth("user", actor), data_dir=tmp_path / "remote")
        service = DualCatalogService(local, remote)
        shell = ProjectManagerShell()
        qtbot.addWidget(shell)
        controller = DesktopController(shell, service, session)
        shell.show()
        shell.rail_actions["profile"].click()
        page = controller.profile_page
        qtbot.waitUntil(lambda: page._worker is None, timeout=15000)
        assert not page.status.isVisible(), page.status.text()
        text = {label.text() for label in page.findChildren(QLabel)}
        assert {"Локальный пользователь", "Ирина", "Контроль качества", "Лаборатория"} <= text
        projects = page.sections["projects"]
        assert [(p["name"], p["roles"]) for p in projects.model.rows] == [("Общий проект", ["Наблюдатель"])]
        assigned = page.sections["assigned"]
        assert [row["target_id"] for row in assigned.model.rows] == [task["item_id"]]
        assert not page.sections["issued"].model.rows
        page.tabs.setCurrentWidget(assigned)
        assigned.open_button.click()
        dialog = controller._department_task_dialog
        qtbot.waitUntil(lambda: dialog._worker is None, timeout=10000)
        assert "Проверить контуры" in dialog.details.toPlainText()
        dialog.close()
        controller._sync_timer.stop()
        controller._agent_timer.stop()
        shell.close_guard = None
        service.stop_sync()
