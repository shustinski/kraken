"""manager_app: layer manager activate."""
from __future__ import annotations
from uuid import uuid4
from kraken_hub.application.remote_error import dialog_error_text
from kraken_manager.domain.project import RepresentationKind


class LayerManagerActivateMixin:
    def _layer_manager_select(self, layer_id: str) -> None:
        dialog = self._layer_dialog
        if dialog is None:
            return
        dialog.select_layer(layer_id)
        self._refresh_layer_pipeline(dialog.project_id, layer_id, background=True)

    def _layer_manager_reorder(self, layer_ids: tuple[str, ...]) -> None:
        workspace = self._workspace
        project = self.service.get_project(self._project_id)
        if workspace is None or project is None:
            return
        layers = self.service.list_layers(project.id)
        try:
            self.service.reorder_layers(
                principal=self.session.principal,
                project=project,
                layers=layers,
                layer_ids=layer_ids,
                idempotency_key=str(uuid4()),
            )
        except Exception as exc:
            self._error(str(exc))
        latest = self.service.get_project(project.id)
        if latest is not None:
            self._load_layers(workspace, latest)

    def _layer_manager_activate(self, representation_id: str) -> None:
        workspace = self._workspace
        if workspace is None:
            return
        layer_id = str(getattr(self._layer_dialog, "selected_layer_id", ""))
        if not layer_id:
            return
        selected = self.service.get_representation(self._project_id, representation_id, layer_id=layer_id)
        if selected is None:
            self._error("Репрезентация больше не доступна.")
            return
        if str(getattr(workspace, "_selected_layer_id", "")) != layer_id:
            identifiers = [representation_id]
            if selected.kind is RepresentationKind.VECTOR and selected.source_image_representation_id:
                identifiers.insert(0, str(selected.source_image_representation_id))
            pending = []
            for identifier in identifiers:
                item = self.service.get_representation(self._project_id, identifier, layer_id=layer_id)
                if item is None:
                    self._error("Репрезентация больше не доступна.")
                    return
                if not item.active:
                    pending.append(item)
            if pending:
                try:
                    for item in pending:
                        self.service.activate_representation(
                            principal=self.session.principal,
                            project=self.service.get_project(self._project_id),
                            layer=self.service.get_layer(self._project_id, layer_id),
                            representation=item,
                            idempotency_key=str(uuid4()),
                        )
                except Exception as exc:
                    self._error(dialog_error_text(exc))
                    return
            self._refresh_layer_pipeline(self._project_id, layer_id)
            return
        if (
            selected is not None
            and selected.kind is RepresentationKind.VECTOR
            and selected.source_image_representation_id is not None
        ):
            # A vector is rendered together with its linked raster.  Activating
            # both keeps the hidden compatibility selectors and the matrix data
            # source on the same pair selected in the graph.
            self._activate_representation(
                workspace,
                self._project_id,
                str(selected.source_image_representation_id),
            )
        self._activate_representation(workspace, self._project_id, representation_id)
        if self._layer_dialog is not None and layer_id:
            self._refresh_layer_pipeline(self._project_id, layer_id)
