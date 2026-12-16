"""manager_app: construction."""
from __future__ import annotations

import logging
from collections.abc import Callable
from PyQt6.QtCore import QThread, QTimer
from kraken_core.plugins import PluginInventoryItem
from kraken_manager.infrastructure.plugin import AgentPluginGateway
from kraken_manager.presentation.qt import (
    LayerManagerDialog,
    ProjectManagerShell,
    ProjectWorkspacePage,
)
from kraken_manager.application.results import UserSession as DesktopSession
from kraken_hub.application.workspace import ProjectWorkspaceService
from kraken_hub.application.workspace import ProjectEventWake

from kraken_hub.presentation.qt.parts.event_matches_node import _RemoteSignalBridge

LOGGER = logging.getLogger(__name__)


class ConstructionMixin:
    def open_czi_viewer(self) -> None:
        from kraken_hub.presentation.qt.czi_viewer import CziViewerWindow

        viewer = getattr(self, "_czi_viewer", None)
        if viewer is None:
            viewer = CziViewerWindow(self.shell)
            self._czi_viewer = viewer
        viewer.show()
        viewer.raise_()

    def generate_thumbnails(self, all_layers: bool) -> None:
        project_id = self._project_id
        workspace = self._workspace
        if project_id is None or workspace is None:
            return
        layer_id = None if all_layers else getattr(workspace, "_selected_layer_id", None)
        if not all_layers and layer_id is None:
            self.shell.statusBar().showMessage("Выберите слой для генерации миниатюр", 6000)
            return
        try:
            count = self.service.regenerate_matrix_tiles(project_id, layer_id=layer_id)
            workspace.matrix_view.reload_generated_thumbnails()
        except Exception as exc:
            self._error(str(exc))
            return
        self.shell.statusBar().showMessage(f"Подготовка миниатюр запущена: {count} сл.", 10000)

    def open_electrical(self) -> None:
        from kraken_hub.presentation.qt.electrical_dialog import ElectricalDialog

        if self._project_id is None:
            self.shell.statusBar().showMessage("Откройте проект для проверки электрической связности", 6000)
            return
        current = getattr(self, "_electrical_dialog", None)
        if current is not None:
            if current._worker is not None:
                current.show()
                current.raise_()
                return
            current.close()
        self._electrical_dialog = ElectricalDialog(
            self.service, self.session.principal, str(self._project_id), self.shell,
            background_workers=self._background_workers,
        )
        self._electrical_dialog.show()

    def open_multilayer(self) -> None:
        from kraken_hub.presentation.qt.multilayer_dialog import MultilayerDialog

        if self._project_id is None:
            self.shell.statusBar().showMessage("Откройте проект для настройки физических слоёв", 6000)
            return
        current = getattr(self, "_multilayer_dialog", None)
        if current is not None:
            if current._worker is not None:
                current.show()
                current.raise_()
                return
            current.close()
        self._multilayer_dialog = MultilayerDialog(
            self.service, self.session.principal, str(self._project_id), self.shell,
            background_workers=self._background_workers,
        )
        self._multilayer_dialog.show()

    def open_quality(self) -> None:
        from kraken_hub.presentation.qt.quality_dialog import QualityDialog
        if self._project_id is None:
            self.shell.statusBar().showMessage("Откройте проект для контроля качества", 6000)
            return
        current = getattr(self, "_quality_dialog", None)
        if current is not None:
            if current._worker is not None:
                current.show()
                current.raise_()
                return
            current.close()
        self._quality_dialog = QualityDialog(
            self.service, self.session.principal, str(self._project_id), self.shell,
            background_workers=self._background_workers,
        )
        self._quality_dialog.show()

    def open_work_frames(self, project_id, scope) -> bool:
        from kraken_hub.presentation.qt.work_frame_viewer import open_work_frames

        return open_work_frames(self, project_id, scope)

    def open_work_planning(self, *, matrix_scope=None, reference=None) -> None:
        from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog

        project_id = reference.project_id if reference else self._project_id
        if project_id is None:
            self.shell.statusBar().showMessage("Откройте проект для планирования работ", 6000)
            return
        dialog = getattr(self, "_work_planning_dialog", None)
        if dialog is not None:
            if dialog._worker is not None:
                if matrix_scope is None and reference is None:
                    dialog.show()
                    dialog.raise_()
                    return
                # Keep the running request alive and open the explicitly requested card or new draft.
            else:
                dialog.close()
        self._work_planning_dialog = WorkPlanningDialog(
            self.service, self.session.principal, str(project_id), self.shell,
            background_workers=self._background_workers,
            initial_work=(reference.plan_id, reference.item_id) if reference else None,
            matrix_scope=matrix_scope, issue_planned_frames=self.issue_planned_frames,
            open_work_frames=self.open_work_frames,
            open_issued_work=self.open_issued_work, cancel_issued_work=self.cancel_issued_work,
        )
        self._work_planning_dialog.show()

    def open_work_reference(self) -> None:
        from PyQt6.QtWidgets import QInputDialog
        from urllib.parse import urlsplit

        from kraken_manager.domain.work_reference import DepartmentTaskReference, WorkReference

        value, accepted = QInputDialog.getText(self.shell, "Открыть задачу", "Ссылка на задачу Kraken")
        if not accepted:
            return
        try:
            department_link = urlsplit(value.strip()).netloc == "department-task"
            reference = DepartmentTaskReference.parse(value) if department_link else WorkReference.parse(value)
        except ValueError as exc:
            self._error(str(exc))
            return
        if isinstance(reference, DepartmentTaskReference):
            self.open_department_task_reference(reference)
        else:
            self.open_work_planning(reference=reference)

    def open_department_task_reference(self, reference) -> None:
        from kraken_hub.presentation.qt.department_panel import DepartmentTaskDialog

        remote = getattr(self.service, "remote", None)
        if not callable(getattr(remote, "department_get_task", None)):
            self._error("Подключитесь к серверу, чтобы открыть задачу отдела")
            return
        previous = getattr(self, "_department_task_dialog", None)
        if previous is not None and previous._worker is None:
            previous.close()
        self._department_task_dialog = DepartmentTaskDialog(
            remote,
            reference,
            self.shell,
            background_workers=self._background_workers,
        )
        self._department_task_dialog.show()

    def __init__(
        self,
        shell: ProjectManagerShell,
        service: ProjectWorkspaceService,
        session: DesktopSession,
        *,
        thumbnail_store_uri: str = "",
        plugin_items: list[PluginInventoryItem] | None = None,
        plugin_launcher: Callable | None = None,
    ) -> None:
        from kraken_hub.presentation.qt.manager_app import LocalAgentRuntime
        self.shell = shell
        self.service = service
        self._plugin_launcher = plugin_launcher
        self.session = session
        self.thumbnail_store_uri = str(thumbnail_store_uri)
        self.plugin_items = {item.metadata.id: item for item in (plugin_items or [])}
        self.agent_runtime = LocalAgentRuntime(
            self.service.data_dir / "agent",
            tuple(plugin_items or ()),
            builtin_stitching=True,
        )
        self._agent_gateway: AgentPluginGateway | None = None
        self._agent_poll_error = ""
        self.my_work_refresh: Callable[[], None] | None = None
        self._agent_timer = QTimer(self.shell)
        self._agent_timer.setInterval(2000)
        self._agent_timer.timeout.connect(self._poll_agent_jobs)
        self._agent_followup_started = False
        self.shell.pageChanged.connect(self._start_agent_followup)
        self.shell.close_guard = self._allow_close
        self._workspace = None
        self._project_id = None
        self._layer_dialog: LayerManagerDialog | None = None
        self._project_workspaces: dict[str, ProjectWorkspacePage] = {}
        self._background_workers: set[QThread] = set()
        from kraken_hub.presentation.qt.personal_profile import PersonalProfilePage
        from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

        self.profile_page = PersonalProfilePage(service, session, self._background_workers)
        shell.replace_page("profile", self.profile_page).deleteLater()
        self.profile_page.openRequested.connect(lambda row: open_profile_target(self, row))
        shell.pageChanged.connect(lambda key: self.profile_page.refresh() if key == "profile" else None)
        self._source_preparation_keys: set[tuple[str, str]] = set()
        self._pending_wakes: dict[tuple[str, str, str, str], ProjectEventWake] = {}
        self._pending_catalog_refresh = False
        from kraken_hub.presentation.qt.remote_change_bus import RemoteChangeBus

        self._change_bus = RemoteChangeBus(self.shell)
        self._remote_status = "offline"
        self._remote_bridge = _RemoteSignalBridge(self.shell)
        self._remote_bridge.wakeReceived.connect(self._on_remote_wake)
        self._remote_bridge.statusChanged.connect(self.shell.set_sync_status)
        self._remote_bridge.statusChanged.connect(self._on_remote_status)
        self._sync_timer = QTimer(self.shell)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.timeout.connect(self._drain_live_wakes)
        stop_sync = getattr(self.service, "stop_sync", None)
        if callable(stop_sync):
            self.shell.destroyed.connect(stop_sync)
        self.catalog_page = shell.page("projects")
        assert self.catalog_page is not None
        self.catalog_page.createRequested.connect(self.create_project)
        self.catalog_page.refreshRequested.connect(self.refresh_projects)
        self.catalog_page.projectActivated.connect(self.open_project)
        self.catalog_page.renameRequested.connect(self.rename_project)
        self.catalog_page.archiveRequested.connect(self.archive_project)
        self.catalog_page.restoreRequested.connect(self.restore_project)
        self.catalog_page.deleteRequested.connect(self.delete_project)
        self.catalog_page.participantsRequested.connect(self.manage_project_participants)
        self.catalog_page.propertiesRequested.connect(self.show_project_properties)
        self.catalog_page.selectionChanged.connect(self._sync_project_permissions)
        self.shell.layersRequested.connect(self.open_layer_manager)
        self.shell.thumbnailsRequested.connect(self.generate_thumbnails)
        self.shell.cziViewerRequested.connect(self.open_czi_viewer)
        self.shell.workPlanningRequested.connect(self.open_work_planning)
        self.shell.workReferenceRequested.connect(self.open_work_reference)
        self.shell.multilayerRequested.connect(self.open_multilayer)
        self.shell.electricalRequested.connect(self.open_electrical)
        self.shell.qualityRequested.connect(self.open_quality)

        self.shell.preferencesRequested.connect(self.open_preferences)
        self.shell.project_tab_activated.connect(self._on_project_tab_activated)
        self.shell.project_tab_close_requested.connect(self._on_project_tab_close_requested)
        self.shell.addProjectRequested.connect(self.refresh_projects)
        self.shell.cellVisualModeChanged.connect(self._set_matrix_visual_mode)
        self.shell.reviewReturnRequested.connect(self.load_review_return)
        self.shell.framePropertiesRequested.connect(self.show_selected_frame)
        self._wire_live_sync()
        self.refresh_projects()
        self._compute_daemon_started = False
        QTimer.singleShot(0, self._start_configured_compute_daemons)

    def _start_configured_compute_daemons(self) -> None:
        """Bring this PC's configured compute workers online when the interface starts.

        A daemon is launched only for plugins the user already configured in the
        Performers page (a saved profile is the opt-in). The work runs off the UI
        thread and never blocks or raises into the interface.
        """
        if self._compute_daemon_started:
            return
        self._compute_daemon_started = True
        from kraken_hub.infrastructure.agent.startup import start_configured_compute_daemons
        from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread

        # Autostart is an optional collaborator feature: agent runtimes without a
        # local data directory (test harnesses, remote-only stand-ins) skip cleanly.
        agent_data_dir = getattr(self.agent_runtime, "data_dir", None)
        if agent_data_dir is None:
            LOGGER.info("Compute worker autostart skipped: agent runtime has no data directory")
            return
        worker = _BackgroundCallThread(lambda: start_configured_compute_daemons(agent_data_dir), parent=self.shell)

        def _note(outcomes: object) -> None:
            for outcome in outcomes or ():  # type: ignore[attr-defined]
                if "error" in outcome:
                    LOGGER.warning("Compute daemon %s did not start: %s", outcome["plugin_id"], outcome["error"])

        worker.succeeded.connect(_note)
        worker.failed.connect(lambda message: LOGGER.warning("Compute worker autostart failed: %s", message))
        self._background_workers.add(worker)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(lambda: self._background_workers.discard(worker))
        worker.start()

    def _start_agent_followup(self, page_key: str = "") -> None:
        if page_key != "my_work" or self._agent_followup_started:
            return
        self._agent_followup_started = True
        self._agent_timer.start()
        self._resume_agent_jobs()
