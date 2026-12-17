"""manager_app: _load_layers splits active/archived layers and wires the restore route."""
from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import pytest

from kraken_hub.presentation.qt.parts.open_layer_manager import OpenLayerManagerMixin
from kraken_hub.presentation.qt.parts.layer_manager_layer_action import LayerManagerLayerActionMixin
from kraken_manager.presentation.qt.layer_management_parts.layer_manager_dialog import LayerManagerDialog
from kraken_manager.presentation.qt.models import LayerListModel

pytest.importorskip("PyQt6")


class _Layer:
    def __init__(self, layer_id: str, name: str, state: str) -> None:
        self.id = layer_id
        self.name = name
        self.type = SimpleNamespace(value="metal")
        self.state = SimpleNamespace(value=state)


class _Event:
    def __init__(self, layer_id: str, reason: str) -> None:
        self.payload = MappingProxyType(
            {"layer": MappingProxyType({"id": layer_id}), "reason": reason}
        )


def test_load_layers_splits_active_and_archived_with_reason(qapp) -> None:
    layers = [_Layer("layer-a", "Metal 1", "active"), _Layer("layer-x", "Metal 9", "archived")]
    controller = type("Ctrl", (OpenLayerManagerMixin,), {})()
    controller.service = SimpleNamespace(
        list_layers=lambda project_id, *, include_archived=False, as_of=None: tuple(layers),
        history=lambda project_id, *, event_types=None, scope_id=None: (_Event("layer-x", "версия устарела"),),
    )
    dialog = LayerManagerDialog("project-1")
    controller._layer_dialog = dialog
    controller._refresh_layer_pipeline = lambda *a, **k: True

    workspace = SimpleNamespace(
        _matrix_project=None,
        layer_model=LayerListModel(),
        sync_layer_tabs=lambda: None,
        _selected_layer_id="",
    )
    project = SimpleNamespace(id="project-1")
    controller._load_layers(workspace, project)

    assert [item.layer_id for item in workspace.layer_model.items()] == ["layer-a"]
    archived = dialog._archived_items
    assert [item.layer_id for item in archived] == ["layer-x"]
    assert archived[0].archive_reason == "версия устарела"


def test_restore_layer_handler_calls_service_and_reloads(qapp) -> None:
    controller = type("Ctrl", (LayerManagerLayerActionMixin,), {})()
    restored: list[dict] = []
    reloads: list[object] = []
    project = SimpleNamespace(id="project-1")
    layer = SimpleNamespace(id="layer-x", name="Metal 9", state=SimpleNamespace(value="archived"))
    get_layer_calls: list[dict] = []

    def get_layer(_pid, _lid, *, include_archived=False, as_of=None):
        # Replicate the real backend: archived layers are hidden unless include_archived is set.
        get_layer_calls.append({"include_archived": include_archived})
        return layer if include_archived or layer.state.value != "archived" else None

    controller.service = SimpleNamespace(
        get_project=lambda _id: project,
        get_layer=get_layer,
        restore_layer=lambda **kwargs: restored.append(kwargs),
    )
    controller.session = SimpleNamespace(principal="actor")
    controller._workspace = object()
    controller._project_id = "project-1"
    controller._error = pytest.fail
    controller._load_layers = lambda _workspace, latest: reloads.append(latest)

    controller._layer_manager_layer_action("layer-x", "restore_layer")

    assert get_layer_calls and get_layer_calls[0]["include_archived"] is True
    assert restored and restored[0]["layer"] is layer
    assert reloads == [project]
