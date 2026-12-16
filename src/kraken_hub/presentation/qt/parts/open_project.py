"""manager_app: open project."""
from __future__ import annotations
import os
from pathlib import Path
from kraken_core.frame_matrix import (
    MatrixSession,
    ThumbnailStoreFactory,
)
from kraken_hub.presentation.qt.layer_matrix import LayerFrameMatrixWidget
from kraken_manager.domain.identity import Permission
from kraken_manager.domain.project import RepresentationKind
from kraken_manager.presentation.qt import (
    ProjectWorkspacePage,
)
from kraken_manager.presentation.qt.models import ProjectListItem
from kraken_hub.presentation.qt.matrix_source import (
    KrakenMatrixAssetSource,
    KrakenMatrixDataSource,
    matrix_session_scope,
)


class OpenProjectMixin:
    def open_project(self, item: ProjectListItem, *, setup_workspace: bool = True) -> None:
        project = self.service.get_project(item.project_id)
        if project is None:
            self._error("Проект больше не доступен")
            self.refresh_projects()
            return
        is_remote = bool(getattr(self.service, "is_remote_project", lambda _id: False)(project.id))
        project_id = str(project.id)
        if project_id in self._project_workspaces:
            self.shell.open_project_tab(project_id, project.name, self._project_workspaces[project_id])
            return
        workspace_binding = self.service.project_workspace(project.id)
        if (
            workspace_binding is None
            and setup_workspace
            and not is_remote
            and Permission.MANAGE_STRUCTURE in self.service.project_permissions(project.id, self.session.principal)
        ):
            workspace_binding = self._setup_project_workspace(project)
        if workspace_binding is not None and not is_remote:
            unavailable = [
                path
                for path in (
                    workspace_binding.source_project_dir,
                    workspace_binding.derived_project_dir,
                )
                if not Path(path).is_dir()
            ]
            if unavailable:
                from PyQt6.QtWidgets import QMessageBox

                QMessageBox.warning(
                    self.shell,
                    "Хранилище недоступно",
                    "Метаданные и история доступны только для просмотра. "
                    "Файловые операции и плагины заблокированы.\n\n"
                    + "\n".join(unavailable),
                )
        cache_root = self.service.data_dir / "cache" / "frame-thumbnails"
        store_uri = (
            self.thumbnail_store_uri
            or os.environ.get("KRAKEN_THUMBNAIL_STORE_URI")
            or f"sqlite:///{cache_root.as_posix()}"
        )
        try:
            thumbnail_store = ThumbnailStoreFactory().create(store_uri)
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning("Кэш миниатюр недоступен (%s): %s", store_uri, exc)
            self.shell.statusBar().showMessage(
                "Кэш миниатюр недоступен, используется память процесса",
                10000,
            )
            thumbnail_store = ThumbnailStoreFactory().create("memory://")
        data_source = KrakenMatrixDataSource(
            self.service,
            project_id=str(project.id),
            matrix_width=project.width,
        )
        asset_source = KrakenMatrixAssetSource(self.service, project_id=str(project.id))
        matrix_view = LayerFrameMatrixWidget(
            project.width,
            project.height,
            project.orientation.value,
            data_source=data_source,
            asset_source=asset_source,
            thumbnail_store=thumbnail_store,
        )
        page = ProjectWorkspacePage(matrix_view=matrix_view)
        self._project_workspaces[project_id] = page
        subscribe = getattr(self.service, "subscribe_project", None)
        if is_remote and callable(subscribe):
            subscribe(project.id)
        workspace = self.shell.open_project_tab(project_id, project.name, page)
        workspace._matrix_data_source = data_source
        workspace._matrix_asset_source = asset_source
        workspace.matrix_view.set_session(
            MatrixSession(
                namespace=str(project.id),
                width=project.width,
                height=project.height,
                # No layer or representation is selected yet; the first
                # _select_layer refresh replaces this scope. Keeping it a
                # non-empty display scope (never the project revision) avoids
                # a spurious reset on every later unrelated project edit.
                source_revision=matrix_session_scope(
                    getattr(workspace, "_selected_layer_id", None),
                    tuple(
                        str(value)
                        for value in (
                            workspace.image_representation_combo.currentData(),
                            workspace.vector_representation_combo.currentData(),
                        )
                        if value
                    ),
                ),
                orientation=project.orientation.value,
                generation=0,
            ),
            data_source=data_source,
            asset_source=asset_source,
        )

        def add_layer() -> None:
            self._add_layer(workspace, project.id)

        workspace.addLayerRequested.connect(add_layer)
        workspace.layerActivated.connect(
            lambda layer_item: self._select_layer(workspace, project.id, layer_item)
        )
        workspace.addImageRepresentationRequested.connect(
            lambda: self._add_representation(workspace, project.id, RepresentationKind.IMAGE)
        )
        workspace.addVectorRepresentationRequested.connect(
            lambda: self._add_representation(workspace, project.id, RepresentationKind.VECTOR)
        )
        workspace.imageRepresentationChanged.connect(
            lambda identifier: self._activate_representation(workspace, project.id, identifier)
        )
        workspace.vectorRepresentationChanged.connect(
            lambda identifier: self._activate_representation(workspace, project.id, identifier)
        )
        matrix_view.set_action_host(self)
        matrix_view.frameActionTriggered.connect(self._on_matrix_frame_action)
        layers = workspace.layer_model.items()
        if layers:
            workspace.layer_tabs.setCurrentIndex(0)
            if getattr(workspace, "_selected_layer_id", None) != layers[0].layer_id:
                self._select_layer(workspace, project.id, layers[0])
        self._configure_analysis(workspace, project.id)

    def _on_project_tab_activated(self, project_id: str | None) -> None:
        if project_id is None:
            self._project_id = None
            self._workspace = None
            return
        self._activate_project(str(project_id))

    def _activate_project(self, project_id: str) -> None:
        project_id = str(project_id)
        if self._layer_dialog is not None:
            self._layer_dialog.hide()
            self._layer_dialog.deleteLater()
            self._layer_dialog = None
        project = self.service.get_project(project_id)
        if project is None:
            self._on_project_tab_close_requested(project_id)
            return
        self._project_id = project_id
        self._workspace = self._project_workspaces[project_id]
        self._workspace.set_project_title(project.name)
        self._workspace.matrix_view.set_visual_modes(*self.shell.visual_modes())
        self._sync_review_return_visibility(project_id)
        self._load_layers(self._workspace, project)
        self._apply_retained_wakes(project_id)

    def _sync_review_return_visibility(self, project_id: str) -> None:
        is_remote = bool(getattr(self.service, "is_remote_project", lambda _id: False)(project_id))
        permissions = self.service.project_permissions(
            project_id,
            self.session.principal if not is_remote else getattr(
                getattr(self.service, "remote", None),
                "auth",
                type("A", (), {"principal": self.session.principal})(),
            ).principal,
        )
        self.shell.review_return_action.setVisible(
            Permission.RETURN_REVIEW in permissions
        )
