"""Exercise property dialogs for block types absent from the populated reference layer."""

from time import perf_counter

import pytest

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QWidget

from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_manager.domain.artifacts import ArtifactScope
from kraken_manager.domain.project import RepresentationKind, RepresentationPurpose
from kraken_manager.domain.stitching import StitchingKind, stitching_series_id
from tests.test_pipeline_runtime_integration import setup


def test_open_supplemental_layer_nodes(qtbot, tmp_path, monkeypatch):
    service, principal, project, layer, _, _ = setup(tmp_path)
    common = dict(principal=principal, project_id=project.id, layer_id=layer.id)
    source = service.create_representation(
        principal=principal,
        project=project,
        layer=layer,
        kind=RepresentationKind.IMAGE,
        name="Additional source",
        idempotency_key="extra-source",
    )
    service.create_representation(
        principal=principal,
        project=project,
        layer=layer,
        kind=RepresentationKind.IMAGE,
        name="Confidence",
        purpose=RepresentationPurpose.CONFIDENCE,
        source_image_representation_id=source.id,
        idempotency_key="confidence",
    )
    service.publish_karakal_analysis(
        **common,
        frame_confidence={str(project.frame_id_at(1, 1)): 0.8},
        report={"ok": True},
        parameters={},
        plugin_version="1.0",
        idempotency_key="analysis",
    )
    path = tmp_path / "stitch.txt"
    path.write_text("coordinates", encoding="utf8")
    for kind in StitchingKind:
        series = service.create_artifact_series(
            **common,
            scope=ArtifactScope.LAYER_ATTACHMENT,
            name=kind.title,
            series_id=stitching_series_id(layer.id, kind),
            idempotency_key=f"series-{kind}",
        )
        service.add_managed_artifact_version(
            principal=principal,
            project_id=project.id,
            series_id=series.id,
            source=path,
            idempotency_key=f"version-{kind}",
        )
    controller = object.__new__(DesktopController)
    controller.service = service
    controller._project_id = project.id
    controller._layer_dialog = None
    controller.shell = QWidget()
    qtbot.addWidget(controller.shell)
    graph = controller._pipeline_snapshot(project.id, layer.id)
    monkeypatch.setattr(controller, "_pipeline_snapshot", lambda *_: pytest.fail("rebuilt graph on open"))
    required = {"missing", "karakal", "confidence", "operation", "stitching"}
    nodes = {n.node_id: n for lane in graph.lanes for n in lane.nodes if n.kind in required}
    assert {n.kind for n in nodes.values()} == required
    assert {n.title for n in nodes.values() if n.kind == "stitching"} == {k.title for k in StitchingKind}
    for node in nodes.values():
        for _ in range(3):
            visible = []

            def close_dialog():
                dialog = QApplication.activeModalWidget()
                dialog.grab()
                visible.append((perf_counter() - start) * 1000)
                dialog.accept()

            QTimer.singleShot(0, close_dialog)
            start = perf_counter()
            controller._show_node_properties(str(layer.id), node)
            assert visible
            print(f"LOCAL_TIMING {node.kind} {node.title} {visible[0]:.1f}")
