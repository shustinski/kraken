from threading import Event
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMainWindow, QTabBar

from kraken_hub.presentation.qt.parts.layer_manager_activate import LayerManagerActivateMixin
from kraken_hub.presentation.qt.parts.open_layer_manager import OpenLayerManagerMixin
from kraken_hub.presentation.qt.parts.refresh_layer_pipeline import RefreshLayerPipelineMixin
from kraken_manager.presentation.qt import LayerManagerDialog, LayerPipelineSnapshot
from kraken_manager.presentation.qt.models import LayerListItem


class Controller(OpenLayerManagerMixin, LayerManagerActivateMixin, RefreshLayerPipelineMixin):
    def __init__(self, qtbot):
        self.shell = QMainWindow()
        qtbot.addWidget(self.shell)
        self.shell.current_page_key = lambda: "project:project"
        self._project_id = "project"
        items = tuple(LayerListItem(layer, layer, "metal", "#ffffff") for layer in ("a", "b", "c"))
        tabs = QTabBar()
        qtbot.addWidget(tabs)
        for item in items:
            index = tabs.addTab(item.name)
            tabs.setTabData(index, item.layer_id)
        self._workspace = SimpleNamespace(
            _selected_layer_id="a", layer_tabs=tabs,
            layer_model=SimpleNamespace(items=lambda: items, layer_by_id=lambda lid: next((i for i in items if i.layer_id == lid), None), replace_items=lambda values: tuple(values)),
            sync_layer_tabs=lambda: None,
            add_image_representation_button=SimpleNamespace(setEnabled=lambda enabled: None),
        )
        self._layer_dialog = LayerManagerDialog("project", self.shell)
        qtbot.addWidget(self._layer_dialog)
        self._layer_dialog.set_layers(list(items), "a")
        self._layer_dialog.set_pipeline(LayerPipelineSnapshot("project", "a"))
        self._layer_dialog.layerSelected.connect(self._layer_manager_select)
        self.main_reads = []
        self.snapshots = []
        self.errors = []
        self._background_workers = set()
        self._error = self.errors.append
        self.service = SimpleNamespace(list_layers=lambda pid: [SimpleNamespace(id=i.layer_id, name=i.name, type=SimpleNamespace(value="metal")) for i in items])

    def _load_representations(self, workspace, project_id, layer_id):
        self.main_reads.append(layer_id)

    _load_selected_layer = _load_representations

    def _pipeline_snapshot(self, project_id, layer_id):
        self.snapshots.append(layer_id)
        return LayerPipelineSnapshot(project_id, layer_id)


def wait_snapshot(qtbot, controller, layer_id):
    qtbot.waitUntil(lambda: controller._layer_dialog.graph._snapshot.layer_id == layer_id
                   and getattr(controller, "_layer_pipeline_worker", None) is None)


def test_manager_selection_and_reopen_preserve_main_layer(qtbot):
    controller = Controller(qtbot)
    controller._layer_dialog.layer_list.setCurrentRow(1)
    wait_snapshot(qtbot, controller, "b")
    assert controller._workspace._selected_layer_id == "a"
    assert controller._workspace.layer_tabs.currentIndex() == 0
    assert controller.main_reads == []
    controller._layer_dialog.hide()
    controller.open_layer_manager()
    assert controller._layer_dialog.selected_layer_id == "b"
    assert controller._layer_dialog.graph._snapshot.layer_id == "b"
    assert controller.main_reads == []


def test_refresh_and_main_switch_preserve_dialog_context(qtbot):
    controller = Controller(qtbot)
    controller._layer_dialog.layer_list.setCurrentRow(1)
    wait_snapshot(qtbot, controller, "b")
    controller._load_layers(controller._workspace, SimpleNamespace(id="project"))
    assert controller._layer_dialog.selected_layer_id == "b"
    controller._select_layer(controller._workspace, "project", controller._workspace.layer_model.layer_by_id("c"))
    assert controller._layer_dialog.selected_layer_id == "b"
    controller._refresh_layer_pipeline("project", "a")
    assert controller._layer_dialog.graph._snapshot.layer_id == "b"
    assert controller.snapshots[-1] == "b"
    controller._layer_dialog.set_pipeline(LayerPipelineSnapshot("project", "a"))
    assert controller._layer_dialog.graph._snapshot.layer_id == "b"


def test_slow_snapshot_keeps_event_loop_alive_and_discards_stale_completion(qtbot):
    controller = Controller(qtbot)
    gate = Event()
    entered = Event()
    def snapshot(project_id, layer_id):
        if layer_id == "b":
            entered.set()
            gate.wait(3)
        controller.snapshots.append(layer_id)
        return LayerPipelineSnapshot(project_id, layer_id)
    controller._pipeline_snapshot = snapshot
    try:
        controller._layer_dialog.layer_list.setCurrentRow(1)
        qtbot.waitUntil(entered.is_set)
        beats = []
        QTimer.singleShot(0, lambda: beats.append(True))
        qtbot.waitUntil(lambda: bool(beats))
        controller._layer_dialog.layer_list.setCurrentRow(2)
        assert controller._layer_dialog.graph._snapshot.layer_id == "c"
        gate.set()
        wait_snapshot(qtbot, controller, "c")
        assert controller.snapshots == ["b", "c"]
        assert controller.main_reads == [] and not controller.errors
    finally:
        gate.set()
        qtbot.waitUntil(lambda: not controller._background_workers)


def test_new_snapshot_wins_over_older_read_of_same_layer(qtbot):
    from kraken_manager.presentation.qt import PipelineLane
    controller = Controller(qtbot)
    gate, entered = Event(), Event()
    def old_snapshot(project_id, layer_id):
        entered.set()
        gate.wait(3)
        return LayerPipelineSnapshot(project_id, layer_id, (PipelineLane("old", "Old", (), ()),))
    controller._pipeline_snapshot = old_snapshot
    try:
        controller._layer_dialog.layer_list.setCurrentRow(1)
        qtbot.waitUntil(entered.is_set)
        current = LayerPipelineSnapshot("project", "b", (PipelineLane("new", "New", (), ()),))
        controller._pipeline_snapshot = lambda *args: current
        controller._refresh_layer_pipeline("project", "b")
        gate.set()
        wait_snapshot(qtbot, controller, "b")
        assert controller._layer_dialog.graph._snapshot == current
    finally:
        gate.set()
        qtbot.waitUntil(lambda: not controller._background_workers)


def test_activate_dialog_vector_uses_its_own_layer_without_main_reads(qtbot):
    from kraken_manager.domain.project import RepresentationKind
    controller = Controller(qtbot)
    controller._layer_dialog.select_layer("b")
    controller.session = SimpleNamespace(principal=object())
    source = SimpleNamespace(id="source-b", kind=RepresentationKind.IMAGE, active=False)
    vector = SimpleNamespace(
        id="vector-b", kind=RepresentationKind.VECTOR, source_image_representation_id=source.id, active=False,
    )
    activated = []
    controller.service.get_representation = lambda pid, rid, *, layer_id: {"source-b": source, "vector-b": vector}[rid]
    controller.service.get_project = lambda pid: SimpleNamespace(id=pid)
    controller.service.get_layer = lambda pid, lid: SimpleNamespace(id=lid)
    controller.service.activate_representation = lambda **kw: activated.append((kw["layer"].id, kw["representation"].id))
    controller._layer_manager_activate("vector-b")
    assert activated == [("b", "source-b"), ("b", "vector-b")]
    assert controller.main_reads == [] and controller._workspace._selected_layer_id == "a"


def test_activate_dialog_skips_images_that_are_already_active(qtbot):
    from kraken_manager.domain.project import RepresentationKind
    controller = Controller(qtbot)
    controller._layer_dialog.select_layer("b")
    controller.session = SimpleNamespace(principal=object())
    source = SimpleNamespace(id="source-b", kind=RepresentationKind.IMAGE, active=True)
    vector = SimpleNamespace(
        id="vector-b", kind=RepresentationKind.VECTOR, source_image_representation_id=source.id, active=False,
    )
    activated = []
    controller.service.get_representation = lambda pid, rid, *, layer_id: {"source-b": source, "vector-b": vector}[rid]
    controller.service.get_project = lambda pid: SimpleNamespace(id=pid)
    controller.service.get_layer = lambda pid, lid: SimpleNamespace(id=lid)
    controller.service.activate_representation = lambda **kw: activated.append((kw["layer"].id, kw["representation"].id))
    controller._layer_manager_activate("vector-b")
    assert activated == [("b", "vector-b")]
    assert controller.main_reads == [] and not controller.errors


def test_activate_dialog_skips_representations_that_are_already_active(qtbot):
    from kraken_manager.domain.project import RepresentationKind
    controller = Controller(qtbot)
    controller._layer_dialog.select_layer("b")
    controller.session = SimpleNamespace(principal=object())
    source = SimpleNamespace(id="source-b", kind=RepresentationKind.IMAGE, active=True)
    vector = SimpleNamespace(
        id="vector-b", kind=RepresentationKind.VECTOR, source_image_representation_id=source.id, active=True,
    )
    activated = []
    controller.service.get_representation = lambda pid, rid, *, layer_id: {"source-b": source, "vector-b": vector}[rid]
    controller.service.get_project = lambda pid: SimpleNamespace(id=pid)
    controller.service.get_layer = lambda pid, lid: SimpleNamespace(id=lid)
    controller.service.activate_representation = lambda **kw: activated.append((kw["layer"].id, kw["representation"].id))
    controller._layer_manager_activate("vector-b")
    assert activated == []
    assert controller.main_reads == [] and not controller.errors


def test_job_uses_target_layer_frames_instead_of_main_selection():
    from kraken_hub.presentation.qt.parts.submit_agent_action import SubmitAgentActionMixin
    submitted = []
    requested = []
    controller = SimpleNamespace(
        _project_id="project", session=SimpleNamespace(principal=object()),
        _workspace=SimpleNamespace(_selected_layer_id="a", matrix_view=SimpleNamespace(
            selected_coordinates=lambda **kw: pytest.fail("Must not consume other layer selection"))),
        agent_runtime=SimpleNamespace(interactive_registry=lambda capability: "registry"),
        _run_remote_interactive_job=lambda *a, **kw: None,
        service=SimpleNamespace(
            get_project=lambda pid: SimpleNamespace(id=pid, frame_id_at=lambda x, y: f"{x}:{y}"),
            is_remote_project=lambda pid: True,
            frame_cells=lambda pid, lid, rid: requested.append((lid, rid)) or [SimpleNamespace(x=2, y=1)],
            submit_plugin_job=lambda **kw: submitted.append(kw) or SimpleNamespace(id="job"),
        ),
    )
    SubmitAgentActionMixin._submit_agent_action_impl(controller, layer_id="b", source_representation_id="source-b",
        capability="dataset.model.train.v1", parameters={}, coordinates=None, profile=None)
    assert requested == [("b", "source-b")]
    assert submitted[0]["coordinates"] == ((2, 1),)


def test_review_dialog_uses_clicked_vector_source_and_frames(qtbot, monkeypatch):
    from PyQt6.QtWidgets import QComboBox, QDialog
    from kraken_hub.presentation.qt.parts import send_selection_review as module
    from kraken_manager.domain.project import RepresentationKind
    shell = QDialog()
    qtbot.addWidget(shell)
    reads = []
    source = SimpleNamespace(id="source-b", kind=RepresentationKind.IMAGE, active=True)
    vector = SimpleNamespace(id="vector-b", kind=RepresentationKind.VECTOR, source_image_representation_id=source.id)
    controller = SimpleNamespace(shell=shell, _project_id="project",
        _workspace=SimpleNamespace(_selected_layer_id="a", matrix_view=SimpleNamespace(
            selected_coordinates=lambda **kw: pytest.fail("Must not consume other layer selection"))),
        service=SimpleNamespace(list_performers=lambda: [SimpleNamespace(id="worker", name="Worker")],
            get_representation=lambda pid, rid, **kw: vector,
            frame_cells=lambda pid, lid, rid, **kw: reads.append((lid, rid)) or [SimpleNamespace(x=2, y=1, artifact_version_id="v", sha256="a"*64)]),
        _error=lambda message: pytest.fail(message))
    monkeypatch.setattr(module, "_run_issue_io", lambda controller, label, operation: operation())
    offered = []
    def inspect(dialog):
        offered.extend(combo.findData("vector_review") >= 0 for combo in dialog.findChildren(QComboBox))
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(QDialog, "exec", inspect)
    module.SendSelectionReviewMixin.issue_work_dialog(controller, layer_id="b", vector_representation_id="vector-b")
    assert reads == [("b", "source-b"), ("b", "vector-b")] and any(offered)


def test_artifact_wake_refreshes_dialog_layer_without_retargeting_it(qtbot):
    from kraken_hub.presentation.qt.parts.poll_agent_jobs import PollAgentJobsMixin
    controller = Controller(qtbot)
    controller._layer_dialog.select_layer("b")
    controller._project_workspaces = {"project": controller._workspace}
    controller._workspace.set_project_title = lambda title: None
    controller.service.get_project = lambda pid: SimpleNamespace(id=pid, name="Project")
    PollAgentJobsMixin._apply_wake_to_active(controller, "project", frozenset({"artifacts"}))
    wait_snapshot(qtbot, controller, "b")
    assert controller.snapshots == ["b"] and controller.main_reads == []


def test_failed_background_snapshot_keeps_selected_layer_and_reports_error(qtbot):
    controller = Controller(qtbot)
    def fail(*args):
        raise ConnectionError("Remote history unavailable")
    controller._pipeline_snapshot = fail
    controller._layer_dialog.layer_list.setCurrentRow(1)
    wait_snapshot(qtbot, controller, "b")
    assert "Remote history unavailable" in controller._layer_dialog.pipeline_status.text()
    assert controller._workspace._selected_layer_id == "a" and not controller.main_reads
    assert controller._layer_dialog.graph._snapshot.lanes == ()


def test_removed_last_layer_clears_graph_and_rejects_old_snapshot(qtbot):
    controller = Controller(qtbot)
    controller._layer_dialog.set_layers([])
    controller._layer_dialog.set_pipeline(LayerPipelineSnapshot("project", "a"))
    assert controller._layer_dialog.selected_layer_id == ""
    assert controller._layer_dialog.graph._snapshot.layer_id == ""


@pytest.mark.parametrize("switch_project", [False, True])
def test_workspace_plugin_return_keeps_original_project_and_main_layer(qtbot, tmp_path, monkeypatch, switch_project):
    from PyQt6.QtWidgets import QMessageBox
    from kraken_core.plugin_protocol import WorkspacePluginResultV1
    from kraken_hub.presentation.qt.parts.monitor_workspace_result import MonitorWorkspaceResultMixin
    controller = Controller(qtbot)
    controller._layer_dialog.select_layer("b")
    controller.session = SimpleNamespace(principal=object())
    calls = []
    controller.service.get_project = lambda pid: calls.append(("project", pid)) or SimpleNamespace(id=pid)
    controller.service.get_layer = lambda pid, lid: SimpleNamespace(id=lid)
    controller.service.publish_workspace_plugin_result = lambda **kw: calls.append(("publish", kw["project"].id, kw["layer"].id)) or (SimpleNamespace(path="saved"), None)
    manifest = tmp_path / "result.json"
    manifest.write_text("{}")
    monkeypatch.setattr(WorkspacePluginResultV1, "read", lambda path: object())
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    MonitorWorkspaceResultMixin._monitor_workspace_result(controller, SimpleNamespace(poll=lambda: 0),
        result_manifest=str(manifest), workspace_run_id="run", layer_id="b")
    if switch_project:
        controller._project_id = "other-project"
        controller._layer_dialog = None
    qtbot.waitUntil(lambda: any(call[0] == "publish" for call in calls), timeout=3000)
    qtbot.waitUntil(lambda: not controller._background_workers)
    assert ("publish", "project", "b") in calls
    assert not controller.main_reads and controller._workspace._selected_layer_id == "a"
