"""manager_app: load representations."""

from __future__ import annotations
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial

from PyQt6.QtCore import pyqtSignal

from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread
from kraken_manager.domain.identity import Permission
from kraken_manager.domain.project import Representation, RepresentationKind, RepresentationPurpose


@dataclass(frozen=True)
class _LayerChoices:
    images: list[Representation]
    vectors: list[Representation]
    image: Representation | None
    vector_id: str

    @property
    def linked_source(self) -> Representation | None:
        image = self.image
        if (
            image
            and image.purpose is RepresentationPurpose.SOURCE
            and image.source
            and image.source != "managed-import"
        ):
            return image
        return None


class _LayerSelectionThread(_BackgroundCallThread):
    choicesReady = pyqtSignal(object, object)


class LoadRepresentationsMixin:
    def _set_matrix_visual_mode(self, _channel: str, _mode: str) -> None:
        workspace = self._workspace
        if workspace is not None:
            workspace.matrix_view.set_visual_modes(*self.shell.visual_modes())

    def _read_layer_choices(self, project_id, layer_id, current_image_id: str, current_vector_id: str) -> _LayerChoices:
        images = sorted(
            self.service.list_representations(project_id, layer_id, kind=RepresentationKind.IMAGE),
            key=lambda value: (not value.active, value.name.casefold()),
        )
        selected = next((item for item in images if str(item.id) == current_image_id), images[0] if images else None)
        current_image_id = str(selected.id) if selected else ""
        vectors = sorted(
            self.service.list_representations(
                project_id,
                layer_id,
                kind=RepresentationKind.VECTOR,
                source_image_representation_id=current_image_id,
            )
            if current_image_id
            else (),
            key=lambda value: (not value.active, value.name.casefold()),
        )
        if not any(str(item.id) == current_vector_id for item in vectors):
            current_vector_id = str(vectors[0].id) if vectors else ""
        return _LayerChoices(images, vectors, selected, current_vector_id)

    def _display_layer_choices(self, workspace, choices: _LayerChoices) -> None:
        workspace.set_representations(
            images=[(str(item.id), item.name) for item in choices.images],
            vectors=[(str(item.id), item.name) for item in choices.vectors],
            selected_image_id=str(choices.image.id) if choices.image else "",
            selected_vector_id=choices.vector_id,
        )
        workspace.add_vector_representation_button.setEnabled(bool(choices.images))

    def _load_representations(self, workspace, project_id, layer_id) -> None:
        # Explicit edits need their updated selectors immediately. Supersede an older tab read.
        workspace._layer_selection_request = None
        workspace._queued_layer_selection = None
        worker = getattr(workspace, "_layer_selection_worker", None)
        if worker is not None:
            worker.requestInterruption()
        choices = self._read_layer_choices(
            project_id,
            layer_id,
            str(workspace.image_representation_combo.currentData() or ""),
            str(workspace.vector_representation_combo.currentData() or ""),
        )
        self._display_layer_choices(workspace, choices)
        workspace._displayed_layer_id = layer_id
        self._refresh_matrix(workspace, project_id)
        source = choices.linked_source
        if (
            source is not None
            and getattr(self.service, "is_remote_project", lambda _: False)(project_id)
            and self._has_permission(Permission.IMPORT_ARTIFACT)
        ):
            self._ensure_agent_source_ready(
                layer_id=str(layer_id),
                source_representation_id=str(source.id),
                retry=lambda: self._refresh_matrix(workspace, project_id),
            )

    def _load_selected_layer(self, workspace, project_id, layer_id) -> None:
        if not getattr(self.service, "is_remote_project", lambda _: False)(project_id):
            self._load_representations(workspace, project_id, layer_id)
            return

        old_image = str(workspace.image_representation_combo.currentData() or "")
        old_vector = str(workspace.vector_representation_combo.currentData() or "")
        request = object()
        workspace._layer_selection_request = request
        if getattr(workspace, "_displayed_layer_id", None) != layer_id:
            workspace._displayed_layer_id = None
            workspace.set_representations()
            workspace.add_vector_representation_button.setEnabled(False)
            workspace.matrix_view.set_data_source(None)
            data_source = getattr(workspace, "_matrix_data_source", None)
            if data_source is not None:
                data_source.set_context(layer_id="", representation_ids=())
            workspace._set_matrix_message("Загрузка слоя…")
        previous = getattr(workspace, "_layer_selection_worker", None)
        if previous is not None:
            previous.requestInterruption()
            workspace._queued_layer_selection = layer_id
            return

        known_project = getattr(workspace, "_matrix_project", None)
        principal = self.session.principal

        def read():
            choices = self._read_layer_choices(project_id, layer_id, old_image, old_vector)
            if worker.isInterruptionRequested():
                return None
            project = known_project or self.service.get_project(project_id)
            if project is None:
                raise ValueError("Проект больше не доступен")
            worker.choicesReady.emit(project, choices)
            source = choices.linked_source
            if source is None or worker.isInterruptionRequested():
                return None
            count, registered = self.service.source_frame_counts(project_id, layer_id, source.id)
            if count and (registered is None or count >= registered):
                return None
            if worker.isInterruptionRequested() or Permission.IMPORT_ARTIFACT not in self.service.project_permissions(
                project_id, principal
            ):
                return None
            layer = self.service.get_layer(project_id, layer_id)
            if layer is None:
                raise ValueError("Слой больше не доступен")
            return project, layer, source

        def still_selected():
            return (
                self._project_workspaces.get(str(project_id)) is workspace and workspace._selected_layer_id == layer_id
            )

        def display(project, choices):
            if still_selected() and workspace._layer_selection_request is request:
                workspace._set_matrix_message("")
                workspace._displayed_layer_id = layer_id
                self._display_layer_choices(workspace, choices)
                self._refresh_matrix(workspace, project_id, project=project)

        def prepare_if_needed(source):
            if source is not None and still_selected() and workspace._layer_selection_request is request:

                def refresh():
                    if still_selected():
                        self._refresh_matrix(workspace, project_id)

                self._prepare_agent_source(*source, refresh)

        def failed(message):
            if still_selected() and workspace._layer_selection_request is request:
                workspace._set_matrix_message(message)
                self._error(message)

        def finished():
            self._background_workers.discard(worker)
            if self._project_workspaces.get(str(project_id)) is workspace:
                workspace._layer_selection_worker = None
                queued = getattr(workspace, "_queued_layer_selection", None)
                workspace._queued_layer_selection = None
                if queued is not None and workspace._selected_layer_id == queued:
                    self._load_selected_layer(workspace, project_id, queued)
            worker.deleteLater()

        worker = _LayerSelectionThread(partial(copy_context().run, read), parent=self.shell)
        workspace._layer_selection_worker = worker
        self._background_workers.add(worker)
        worker.choicesReady.connect(display)
        worker.succeeded.connect(prepare_if_needed)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.start()
