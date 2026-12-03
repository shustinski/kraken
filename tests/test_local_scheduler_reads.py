"""Local periodic execution discovers workflow candidates instead of scanning layers."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from PyQt6.QtWidgets import QMainWindow

from kraken_hub.composition.catalog import DualCatalogService
from kraken_hub.composition.parts.pipeline_execution import PipelineExecutionMixin
from kraken_hub.presentation.qt.parts.pipeline_controller import PipelineControllerMixin
from kraken_hub.presentation.qt.parts.rename_project import RenameProjectMixin
from kraken_manager.application.errors import NotFoundError
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.identity import Principal
from kraken_manager.domain.project import ProjectState, StructureState
from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore


def forbidden(*_args, **_kwargs):
    raise AssertionError("Broad or dormant workflow read")


def test_local_candidates_use_small_latest_metadata_and_load_only_live_layers(tmp_path, monkeypatch):
    project_id = str(uuid4())
    service = PipelineExecutionMixin()
    service.catalog_root = tmp_path
    events = FilesystemEventStore(tmp_path, project_id)
    actor = ActorSnapshot.from_principal(Principal.local(subject="reader", display_name="Reader"))
    states, layers, ids = {}, {}, {}
    for status in (
        "running",
        "paused",
        "completed",
        "failed",
        "stale",
        "cancelling",
        "draft",
        "cancelled",
        "archived-layer",
        "wrong-project",
        "disappeared",
        "concurrent-cancel",
    ):
        layer_id = str(uuid4())
        ids[status] = layer_id
        state = dict(
            layer_id=layer_id,
            status=status if status in {"draft", "cancelled"} else "running",
            definition={"large-unrelated-definition": "x" * 10000},
        )
        states[layer_id] = dict(state)
        if status in ("paused", "completed", "failed", "stale", "cancelling"):
            state["status"] = states[layer_id]["status"] = status
        if status == "concurrent-cancel":
            states[layer_id]["status"] = "cancelled"
        layers[layer_id] = SimpleNamespace(
            project_id="other" if status == "wrong-project" else project_id,
            state=StructureState.ARCHIVED if status == "archived-layer" else StructureState.ACTIVE,
        )
        stream = "layer-pipeline:" + layer_id
        first = EventEnvelope.create(
            project_id=project_id,
            stream_id=stream,
            revision=1,
            event_type="LayerPipelineWorkflowV1",
            payload={"workflow": dict(state, status="running")},
            actor=actor,
        )
        last = EventEnvelope.create(
            project_id=project_id,
            stream_id=stream,
            revision=2,
            event_type="LayerPipelineWorkflowV1",
            payload={"workflow": state},
            actor=actor,
        )
        action = EventEnvelope.create(
            project_id=project_id,
            stream_id=stream,
            revision=3,
            event_type="LayerPipelineActionRequested",
            payload={"action": "edit"},
            actor=actor,
        )
        events.append(stream, expected_revision=0, events=(first, last, action))
    layer_reads, full_reads, metadata_reads = [], [], []
    service._projection = lambda _project: SimpleNamespace(
        list_layers=forbidden, get_layer=lambda layer: layer_reads.append(layer) or layers[layer]
    )
    original = FilesystemEventStore.latest_project_payloads

    def read_metadata(self, project, **kwargs):
        result = original(self, project, **kwargs)
        assert kwargs["fields"] == (("workflow", "layer_id"), ("workflow", "status"))
        assert all(set(value) == {"layer_id", "status"} for value in result)
        metadata_reads.append(result)
        return result

    monkeypatch.setattr(FilesystemEventStore, "latest_project_payloads", read_metadata)

    def get_state(project, layer):
        full_reads.append(layer)
        if layer == ids["disappeared"]:
            raise NotFoundError("removed concurrently")
        return states[layer]

    service.get_layer_pipeline = get_state
    service.list_layers = forbidden
    result = service.local_pipeline_workflows(project_id)
    assert {state["layer_id"] for state in result} == {
        ids[s] for s in ("running", "paused", "completed", "failed", "stale", "cancelling")
    }
    assert len(metadata_reads) == 1
    assert not {ids["draft"], ids["cancelled"]} & set(layer_reads)
    assert not {ids["draft"], ids["cancelled"], ids["archived-layer"], ids["wrong-project"]} & set(full_reads)


def test_qt_cycle_uses_known_projects_including_archived_and_skips_remote(qtbot):
    shell = QMainWindow()
    qtbot.addWidget(shell)
    controller = PipelineControllerMixin()
    controller.shell = shell
    controller.session = SimpleNamespace(principal="actor")
    controller._background_workers = set()
    controller._known_projects = [
        SimpleNamespace(id="active", state=ProjectState.ACTIVE),
        SimpleNamespace(id="archived", state=ProjectState.ARCHIVED),
        SimpleNamespace(id="remote", state=ProjectState.ACTIVE),
    ]
    candidates, ticks, finished = [], [], []

    def workflows(project):
        candidates.append(project)
        return [
            dict(
                layer_id=project + "-layer",
                status="running" if project == "active" else "completed",
                definition={"operations": [{"coordinates": [[1, 1]]}]},
            )
        ]

    controller.service = SimpleNamespace(
        list_projects=forbidden,
        list_layers=forbidden,
        get_layer_pipeline=forbidden,
        is_remote_project=lambda project: project == "remote",
        local_pipeline_workflows=workflows,
        tick_layer_pipeline=lambda **kwargs: ticks.append(kwargs),
    )
    controller._gateway_for_job = lambda context: "gateway"
    controller._on_pipeline_cycle_finished = finished.append
    controller._schedule_pipeline_cycle()
    qtbot.waitUntil(lambda: controller._pipeline_worker is None, timeout=10000)
    assert candidates == ["active", "archived"]
    assert [(row["project_id"], row["layer_id"]) for row in ticks] == [
        ("active", "active-layer"),
        ("archived", "archived-layer"),
    ]
    assert finished == [1]
    assert not controller._background_workers


def test_catalog_hidden_archived_projects_remain_known_and_remotely_routable():
    visible = SimpleNamespace(id="visible", name="Visible", state=ProjectState.ACTIVE)
    archived = SimpleNamespace(id="archived", name="Archived", state=ProjectState.ARCHIVED)
    remote_reads = []
    catalog = object.__new__(DualCatalogService)
    catalog.local = SimpleNamespace(list_projects=lambda **_kwargs: ())
    catalog.remote = SimpleNamespace(list_projects=lambda **kwargs: remote_reads.append(kwargs) or (visible, archived))
    catalog._remote_ids = set()
    assert catalog.list_projects() == (visible,)
    assert catalog.is_remote_project("archived")
    assert remote_reads == [{"include_archived": True}]
    calls, items = [], []
    controller = RenameProjectMixin()
    controller.service = SimpleNamespace(list_projects=lambda **kwargs: calls.append(kwargs) or (visible, archived))
    for project in (visible, archived):
        project.width, project.height = 1, 1
        project.orientation = SimpleNamespace(value="y_down")
        project.revision, project.storage_profile = 0, "local"
    controller.catalog_page = SimpleNamespace(
        show_archived_check=SimpleNamespace(isChecked=lambda: False),
        project_model=SimpleNamespace(replace_items=items.extend),
    )
    controller.refresh_projects()
    assert controller._known_projects == (visible, archived)
    assert [item.project_id for item in items] == ["visible"]
    assert calls == [{"include_archived": True}]


def test_dual_catalog_local_scheduler_cannot_read_remote_projects():
    from kraken_hub.application.remote_error import RemoteServerError

    catalog = object.__new__(DualCatalogService)
    calls = []
    catalog.local = SimpleNamespace(local_pipeline_workflows=lambda project: calls.append(project) or ("snapshot",))
    catalog._remote_ids = {"remote"}
    assert catalog.local_pipeline_workflows("local") == ("snapshot",)
    with pytest.raises(RemoteServerError, match="unavailable for a server project"):
        catalog.local_pipeline_workflows("remote")
    assert calls == ["local"]
