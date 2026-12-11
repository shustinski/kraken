import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QDialogButtonBox

from kraken_hub.presentation.qt.compute_hosts_dialog import ComputeHostsDialog
from kraken_hub.presentation.qt.compute_profile_dialog import ComputeProfileDialog
from kraken_agent.compute_daemon import DaemonProfile


def test_only_selected_online_matching_machines_reach_submission():
    app = QApplication.instance() or QApplication([])
    rows = [
        dict(
            host_id=name,
            hostname=name,
            plugin_id=plugin,
            state=state,
            hardware={},
            resources={},
            capabilities=["frames.vectorize.v1"],
        )
        for name, plugin, state in (
            ("A", "contour", "ready"),
            ("B", "contour", "busy"),
            ("C", "contour", "offline"),
            ("D", "neuralimage", "ready"),
        )
    ]
    dialog = ComputeHostsDialog(lambda: rows, "contour", operation="frames.vectorize.v1")
    dialog.worker.wait(5000)
    app.processEvents()
    assert dialog.table.rowCount() == 4
    assert not dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    for row in (0, 1):
        dialog.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
    assert dialog.parameters()["compute_host_ids"] == ["A", "B"]
    for row in (2, 3):
        assert not dialog.table.item(row, 0).flags() & Qt.ItemFlag.ItemIsUserCheckable
    assert dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    dialog.close()


def test_local_profiles_save_independently_and_validate_before_replacing(tmp_path, qtbot):
    token = tmp_path / "machine-token"
    token.write_text("local-fixture-value")
    for plugin, cpu in (("contour", 4), ("neuralimage", 2)):
        dialog = ComputeProfileDialog(plugin, tmp_path, "http://localhost:8080")
        qtbot.addWidget(dialog)
        dialog.token.setText(str(token))
        dialog.threads.setValue(cpu)
        dialog.apply("save")
        assert DaemonProfile.load(dialog.path, plugin).resources.cpu_threads == cpu
        assert token.read_text() not in dialog.path.read_text(encoding="utf-8")
    previous = dialog.path.read_bytes()
    dialog.device.setCurrentText("cuda:0")
    dialog.apply("save")
    assert dialog.path.read_bytes() == previous
    reopened = ComputeProfileDialog("contour", tmp_path, "")
    qtbot.addWidget(reopened)
    assert reopened.threads.value() == 4
    assert reopened.token.text() == str(token)


def test_server_layer_action_uses_chosen_hosts_without_starting_desktop_worker(qtbot, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QMainWindow
    from kraken_hub.presentation.qt.manager_app import DesktopController
    from kraken_manager.presentation.qt import PipelineNode
    from tests.test_server_workspace_inputs import _server_layer

    server, service, session, project, layer, _, source, context = _server_layer(tmp_path)
    server.materialize_representation_inputs(str(project.id), str(layer.id), str(source.id), context)
    controller = object.__new__(DesktopController)
    controller.service, controller.session, controller._project_id = service, session, project.id
    controller.shell = QMainWindow()
    qtbot.addWidget(controller.shell)
    controller._layer_dialog = None
    controller._request_agent_followup = lambda: None
    controller._workspace = SimpleNamespace(
        _selected_layer_id=str(layer.id),
        matrix_view=SimpleNamespace(selected_coordinates=lambda **_: pytest.fail("Main matrix selection leaked")),
    )
    controller._has_permission = lambda _: True
    controller._ensure_agent_source_ready = lambda **_: True
    node = PipelineNode("input", "Images", "source", representation_id=str(source.id))
    controller._pipeline_snapshot = lambda *_: SimpleNamespace(lanes=[SimpleNamespace(lane_id=source.id, nodes=[node])])
    service.is_remote_project = lambda _: True
    service.compute_hosts = lambda: [
        dict(
            host_id="selected",
            hostname="Lab",
            plugin_id="contour",
            state="ready",
            hardware={},
            resources={},
            capabilities=["frames.vectorize.v1"],
        ),
    ]
    submitted = []

    def submit(**values):
        submitted.append(values)
        return SimpleNamespace(id="job")

    service.submit_plugin_job = submit
    service.record_layer_pipeline_action = lambda **_: None

    def select(dialog):
        qtbot.waitUntil(lambda: dialog.worker is None)
        dialog.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        dialog.batch_size.setValue(3)
        return 1

    monkeypatch.setattr(ComputeHostsDialog, "exec", select)
    controller._layer_manager_action(str(layer.id), node, "pool_vectorize")
    [job] = submitted
    assert job["gateway"] is None
    assert set(job["coordinates"]) == {(1, 1), (1, 2)}
    assert job["parameters"] == dict(
        source_representation_id=str(source.id),
        compute_host_ids=["selected"],
        compute_batch_size=3,
        execution_host="server",
        execution_mode="headless",
        input_transport="server",
    )
