"""Frames selected in the main matrix never leak into Layer Manager actions."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from kraken_hub.presentation.qt.parts.layer_manager_action import LayerManagerActionMixin
from kraken_hub.presentation.qt.parts.submit_agent_action import SubmitAgentActionMixin
from kraken_manager.domain.project import RepresentationKind
from kraken_manager.presentation.qt import LayerPipelineSnapshot, PipelineLane, PipelineNode

LAYER_FRAMES = ((1, 1), (2, 1), (1, 2), (2, 2))


def _main_window_on(layer_id):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Layer Manager must not read main window selection")

    combo = SimpleNamespace(currentData=forbidden)
    return SimpleNamespace(
        _selected_layer_id=layer_id,
        matrix_view=SimpleNamespace(selected_coordinates=forbidden),
        image_representation_combo=combo,
        vector_representation_combo=combo,
    )


def _vector(identifier, *, active, age_days):
    return SimpleNamespace(
        id=identifier, kind=RepresentationKind.VECTOR, active=active, source_image_representation_id="source-b",
        created_at=datetime(2026, 1, 1, tzinfo=UTC) - timedelta(days=age_days),
    )


class _LayerManagerController(LayerManagerActionMixin, SubmitAgentActionMixin):
    def __init__(self):
        self._project_id = "project"
        self._workspace = _main_window_on("b")
        self._layer_dialog = None
        self.session = SimpleNamespace(principal=object())
        self.submitted, self.recorded, self.errors = [], [], []
        self.agent_runtime = SimpleNamespace(interactive_registry=lambda _capability: "registry")
        self.shell = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *_args: None))
        self.service = SimpleNamespace(
            get_project=lambda pid: SimpleNamespace(id=pid, frame_id_at=lambda x, y: f"{x}:{y}"),
            is_remote_project=lambda _pid: True,
            frame_cells=lambda _pid, _lid, _rid: [SimpleNamespace(x=x, y=y) for x, y in LAYER_FRAMES],
            list_representations=lambda *_args, **_kwargs: (
                _vector("old-cif", active=False, age_days=0), _vector("primary-cif", active=True, age_days=3),
            ),
            submit_plugin_job=lambda **kw: self.submitted.append(kw) or SimpleNamespace(id="job"),
            record_layer_pipeline_action=lambda **kw: self.recorded.append(kw),
        )

    def _error(self, message):
        self.errors.append(message)

    def _action_availability(self, _action):
        return True, ""

    @staticmethod
    def _action_requirement(_action):
        return "contour", "frames.dataset.prepare.v1", "interactive"

    def _pipeline_snapshot(self, project_id, layer_id):
        lane = PipelineLane("source-b", "Images", (PipelineNode("source-b", "Images", "source", "", "source-b"),), ())
        return LayerPipelineSnapshot(project_id, layer_id, (lane,))

    def _ensure_agent_source_ready(self, **_kwargs):
        return True

    def _run_remote_interactive_job(self, *_args, **_kwargs):
        return None


def test_prepare_dataset_from_layer_manager_uses_whole_layer_not_main_selection():
    controller = _LayerManagerController()
    node = PipelineNode("source-b", "Images", "source", "", "source-b")

    controller._layer_manager_action("b", node, "prepare_dataset")

    assert controller.errors == []
    (job,) = controller.submitted
    assert job["coordinates"] == LAYER_FRAMES
    assert job["parameters"]["vector_representation_id"] == "primary-cif"
    assert controller.recorded[0]["action"] == "prepare_dataset"


def test_issue_work_from_layer_manager_ignores_main_selection_on_same_layer(qtbot, monkeypatch):
    from PyQt6.QtWidgets import QComboBox, QDialog
    from kraken_hub.presentation.qt.parts import send_selection_review as module

    shell = QDialog()
    qtbot.addWidget(shell)
    reads = []
    source = SimpleNamespace(id="source-b", kind=RepresentationKind.IMAGE, active=True)
    vector = _vector("vector-b", active=True, age_days=0)
    controller = SimpleNamespace(
        shell=shell, _project_id="project", _workspace=_main_window_on("b"),
        service=SimpleNamespace(
            list_performers=lambda: [SimpleNamespace(id="worker", name="Worker")],
            list_representations=lambda _pid, _lid: (source, vector),
            frame_cells=lambda _pid, lid, rid, **_kw: reads.append((lid, rid)) or [
                SimpleNamespace(x=x, y=y, artifact_version_id="v", sha256="a" * 64) for x, y in LAYER_FRAMES
            ],
        ),
        _error=lambda message: pytest.fail(message),
    )
    monkeypatch.setattr(module, "_run_issue_io", lambda _controller, _label, operation: operation())
    offered = []

    def inspect(dialog):
        offered.extend(box.findData("train") >= 0 for box in dialog.findChildren(QComboBox))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect)
    module.SendSelectionReviewMixin.issue_work_dialog(controller, preset_kind="train", layer_id="b")

    assert reads == [("b", "source-b"), ("b", "vector-b")]
    assert any(offered)
