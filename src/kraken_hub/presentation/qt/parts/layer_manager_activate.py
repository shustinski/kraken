"""manager_app: layer manager activate."""
from __future__ import annotations
from uuid import uuid4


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

