"""manager_app: run remote interactive job."""

from __future__ import annotations
from collections.abc import Callable
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Protocol
from PyQt6.QtWidgets import QProgressDialog
from kraken_core.plugins import is_plugin_launchable
from kraken_manager.domain.identity import Permission

from kraken_hub.presentation.qt.parts.layer_create_thread import _LayerCreateThread

if TYPE_CHECKING:
    from PyQt6.QtCore import QThread

    from kraken_core.plugins import PluginInventoryItem
    from kraken_hub.application.workspace import ProjectWorkspaceService
    from kraken_manager.application.results import UserSession
    from kraken_manager.presentation.qt import ProjectManagerShell, ProjectWorkspacePage

    class LayerController(Protocol):
        """Desktop state shared by layer actions and the remote job dialog."""

        shell: ProjectManagerShell
        service: ProjectWorkspaceService
        session: UserSession
        _project_id: str | None
        _workspace: ProjectWorkspacePage | None

        def _error(self, text: str) -> None: ...
        def _load_representations(self, workspace: ProjectWorkspacePage, project_id: str, layer_id: str) -> None: ...
        def _action_requirement(self, action: str) -> tuple[str, str, str]: ...
        def _action_availability(
            self, action: str, *, permissions: frozenset[Permission] | None = None
        ) -> tuple[bool, str]: ...

    class _RemoteJobController(LayerController, Protocol):
        plugin_items: dict[str, PluginInventoryItem]
        my_work_refresh: Callable[[], None] | None
        _background_workers: set[QThread]

        def _has_permission(self, permission: Permission) -> bool: ...
        def _refresh_layer_pipeline(self, project_id: str, layer_id: str, *, background: bool = False) -> bool: ...


# Display names for the job dialog; progress titles must not claim Contour for
# NeuralImage work (recognize, confidence, training) started from the pipeline.
_PLUGIN_DISPLAY_BY_CAPABILITY = {
    "frames.vectorize.v1": "Contour",
    "frames.dataset.prepare.v1": "Contour",
    "frames.binary-segment.v1": "NeuralImage",
    "frames.binary-segment.v2": "NeuralImage",
    "frames.confidence.v1": "NeuralImage",
    "dataset.model.train.v1": "NeuralImage",
}


class RunRemoteInteractiveJobMixin:
    def _run_remote_interactive_job(self: _RemoteJobController, job, *, registry) -> None:
        project_id = str(job.project_id)
        layer_id = str(job.layer_id)
        plugin_name = _PLUGIN_DISPLAY_BY_CAPABILITY.get(str(getattr(job, "capability", "")), "Kraken")
        live_host = getattr(self, "_live_control_host", None)
        live_environment = live_host.environment() if live_host is not None else {}
        launch_options = {"live_environment": live_environment} if live_environment else {}
        dialog = QProgressDialog("", "", 0, 0, self.shell)
        dialog.setWindowTitle(f"{plugin_name}: выполнение задания")
        dialog.setCancelButton(None)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setMinimumDuration(0)
        dialog.hide()

        def perform(*, progress, cancelled):
            return self.service.run_interactive_job(
                project_id,
                job.id,
                registry=registry,
                progress=progress,
                **launch_options,
            )

        worker = _LayerCreateThread(
            perform,
            cancelled=Event(),
            parent=self.shell,
        )
        workers = getattr(self, "_background_workers", None)
        if workers is None:
            workers = set()
            self._background_workers = workers
        workers.add(worker)

        def update_progress(done: int, total: int, label: str) -> None:
            dialog.setLabelText(f"{label}\nФайлов: {done} из {total}" if total else label)
            dialog.setRange(0, total)
            dialog.setValue(done)
            dialog.show()

        def finished(result) -> None:
            dialog.close()
            imported = result.get("imported", {})
            state = imported.get("job", {}).get("state", "")
            if state == "cancelled":
                self.shell.statusBar().showMessage("Задание отменено.", 10000)
            elif state == "failed":
                self._error(f"{plugin_name} завершил задание со статусом: {state}")
            elif imported.get("requires_partial_confirmation"):
                self._error("Плагин вернул неполный результат. Проверьте задание в разделе «Моя работа».")
            else:
                self.shell.statusBar().showMessage(f"Результаты {plugin_name} сохранены в проекте.", 10000)
            if (
                self._workspace is not None
                and str(self._project_id) == project_id
                and str(getattr(self._workspace, "_selected_layer_id", "")) == layer_id
            ):
                self._load_representations(self._workspace, project_id, layer_id)
            self._refresh_layer_pipeline(project_id, layer_id, background=True)
            if self.my_work_refresh is not None:
                self.my_work_refresh()

        def failed(message: str) -> None:
            dialog.close()
            self._error(f"Не удалось завершить обработку {plugin_name}: {message}")

        worker.progress.connect(update_progress)
        worker.succeeded.connect(finished)
        worker.failed.connect(failed)
        worker.finished.connect(lambda: workers.discard(worker))
        worker.finished.connect(dialog.deleteLater)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    @staticmethod
    def _action_requirement(action: str) -> tuple[str, str, str]:
        return {
            "prepare_dataset": ("contour", "frames.dataset.prepare.v1", "interactive"),
            "edit_dataset": ("contour", "frames.dataset.prepare.v1", "interactive"),
            "vectorize": ("contour", "frames.vectorize.v1", "interactive"),
            "train": ("neuralimage", "dataset.model.train.v1", "interactive"),
            "recognize": ("neuralimage", "frames.binary-segment.v2", "interactive"),
            "recognize_external": ("neuralimage", "frames.binary-segment.v2", "headless"),
            "confidence": ("neuralimage", "frames.confidence.v1", "headless"),
            "karakal": ("karakal", "layer.confidence.analyze.v1", "headless"),
        }.get(action, ("", "", ""))

    def _menu_action_availability(self: _RemoteJobController) -> Callable[[str], tuple[bool, str]]:
        """Use one fresh permission snapshot for this menu preparation only."""
        permissions = (
            frozenset(self.service.project_permissions(self._project_id, self.session.principal))
            if self._project_id is not None
            else frozenset()
        )
        return partial(self._action_availability, permissions=permissions)

    def _action_availability(
        self: _RemoteJobController,
        action: str,
        *,
        permissions: frozenset[Permission] | None = None,
    ) -> tuple[bool, str]:
        has_permission = self._has_permission if permissions is None else permissions.__contains__
        if action == "issue_work":
            if not has_permission(Permission.ASSIGN_WORK):
                return False, "Недостаточно прав для выдачи работы"
            return True, ""
        if action in {
            "manage_stitching",
            "add_external_vector",
            "add_image_representation",
            "archive_representation",
            "rename_representation",
            "edit_representation_note",
            "activate_representation",
            "deactivate_representation",
            "delete_pipeline_step",
            "delete_layer",
            "rename_layer",
            "archive_layer",
            "restore_layer",
            "assign_review_layers",
        }:
            if not has_permission(Permission.MANAGE_STRUCTURE):
                return False, "Недостаточно прав для изменения структуры проекта"
            return True, ""
        if action == "export_selection":
            if not has_permission(Permission.VIEW_PROJECT):
                return False, "Недостаточно прав для выгрузки"
            return True, ""
        if action == "open_in_contour":
            action = "vectorize"
        if not has_permission(Permission.RUN_PLUGIN):
            return False, "Недостаточно прав для запуска плагинов"
        if action in {"pool_vectorize", "pool_recognize", "pool_confidence", "pool_train"}:
            if getattr(self.service, "is_remote_project", lambda _id: False)(self._project_id):
                return True, ""
            return False, "Для запуска на выбранных ПК нужен серверный проект"
        if action == "continue_pipeline_step":
            return True, ""
        requirement = self._action_requirement(action)
        if not requirement[0]:
            return False, f"Неизвестное действие: {action}"
        plugin_id, operation, mode = requirement
        if plugin_id == "karakal" and getattr(self.service, "is_remote_project", lambda _id: False)(self._project_id):
            return True, ""
        inventory = self.plugin_items.get(plugin_id)
        if inventory is None or not is_plugin_launchable(inventory) or not inventory.metadata.enabled:
            return False, f"Плагин {plugin_id} не установлен или отключён"
        capability = next(
            (item for item in inventory.metadata.capabilities if item.operation == operation and mode in item.modes),
            None,
        )
        if capability is None:
            return False, f"Плагин {plugin_id} не поддерживает {operation} в режиме {mode}"
        return True, ""
