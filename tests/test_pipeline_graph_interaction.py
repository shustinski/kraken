from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QPoint, QPointF, QSettings, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QGraphicsTextItem, QInputDialog, QMenu, QMessageBox

from kraken_manager.presentation.qt.layer_management_parts.format_scalar import (
    LayerPipelineSnapshot, PipelineLane, PipelineNode,
)
from kraken_manager.presentation.qt.layer_management_parts.pipeline_graph_view import PipelineGraphView
from kraken_manager.presentation.qt.layer_management_parts.layer_manager_dialog import LayerManagerDialog
from kraken_hub.presentation.qt.parts.layer_manager_action import LayerManagerActionMixin
from kraken_hub.presentation.qt.parts.archive_layer_representation import ArchiveLayerRepresentationMixin


def graph(qtbot, tmp_path, nodes, edges=()):
    settings = QSettings(str(tmp_path / "graph.ini"), QSettings.Format.IniFormat)
    settings.setValue("layer-manager/project/layer/expanded-lane", "lane")
    view = PipelineGraphView(settings)
    qtbot.addWidget(view)
    view.resize(850, 400)
    snapshot = LayerPipelineSnapshot("project", "layer", (
        PipelineLane("lane", "Lane", tuple(nodes), tuple(edges)),
    ))
    view.set_snapshot(snapshot)
    view.show()
    return view, snapshot


def test_double_click_highlights_input_and_output_chains(qtbot, tmp_path):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("source", "Images", "source"),
        PipelineNode("job", "Chosen", "job"),
        PipelineNode("result", "Result", "vector"),
        PipelineNode("sibling", "Other", "job"),
    ], [("source", "job"), ("job", "result"), ("source", "sibling")])
    start = view.mapFromScene(view._items["job"].sceneBoundingRect().center())
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    assert {key for key, item in view._items.items() if item.opacity() == 1} == {"source", "job", "result"}
    assert [edge.opacity() == 1 for edge, _, _ in view._edges] == [True, True, False]
    assert {node.node_id for node in view._selected_nodes()} == {"job"}
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(10, view.viewport().height() - 10))
    assert all(item.opacity() == 1 for item in view._items.values())


def test_click_on_cif_only_focuses_without_changing_board(qtbot, tmp_path):
    node = PipelineNode("cif", "CIF", "vector", representation_id="cif")
    view, snapshot = graph(qtbot, tmp_path, [node])
    view._items["cif"].setPos(500, 400)
    before = {key: QPointF(item.pos()) for key, item in view._items.items()}
    center = view.mapFromScene(view._items["cif"].sceneBoundingRect().center())
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    assert view._focused_node_id == "cif"
    assert view._snapshot is snapshot
    assert {key: QPointF(item.pos()) for key, item in view._items.items()} == before
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    assert view._focused_node_id == "cif"
    assert view._snapshot is snapshot


def test_double_click_on_collapsed_card_highlights_without_expanding(qtbot, tmp_path):
    view, _ = graph(qtbot, tmp_path, [PipelineNode("job", "Job", "job")])
    view.collapse_lane("lane")
    item = view._items["lane:blackbox"]
    center = view.mapFromScene(item.sceneBoundingRect().center())
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    assert not view._click_timer.isActive()
    assert view._selected_nodes() == (item.node,)
    assert view._expanded_lane_id == ""
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    qtbot.waitUntil(lambda: view._expanded_lane_id == "lane")


@pytest.mark.parametrize("horizontal", [False, True])
def test_mouse_wheel_scrolls_requested_axis(qtbot, tmp_path, horizontal):
    view, _ = graph(qtbot, tmp_path, [PipelineNode("job", "Job", "job")])
    view.graph_scene.setSceneRect(0, 0, 2000, 2000)
    vertical_bar, horizontal_bar = view.verticalScrollBar(), view.horizontalScrollBar()
    vertical_bar.setValue(200)
    horizontal_bar.setValue(200)
    modifier = Qt.KeyboardModifier.ShiftModifier if horizontal else Qt.KeyboardModifier.NoModifier
    event = QWheelEvent(
        QPointF(20, 20), QPointF(20, 20), QPoint(), QPoint(0, -120),
        Qt.MouseButton.NoButton, modifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    QApplication.sendEvent(view.viewport(), event)
    assert (vertical_bar.value() > 200) is (not horizontal)
    assert (horizontal_bar.value() > 200) is horizontal


@pytest.mark.parametrize("kind", ["source", "vector"])
def test_drag_survives_refresh_and_click_only_focuses(qtbot, tmp_path, kind):
    view, snapshot = graph(qtbot, tmp_path, [PipelineNode("node", "Title", kind)])
    item = view._items["node"]
    original = QPointF(item.pos())
    start = view.mapFromScene(item.mapToScene(QPointF(80, 20)))
    end = start + QPoint(70, 45)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end, delay=30)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    assert item.pos() != original
    moved = QPointF(item.pos())
    view.set_snapshot(snapshot)
    assert view._items["node"].pos() == moved
    click = view.mapFromScene(view._items["node"].mapToScene(QPointF(80, 20)))
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=click)
    assert view._focused_node_id == "node"
    assert view._snapshot is snapshot


def test_note_wraps_and_persists_and_can_be_cleared(qtbot, tmp_path, monkeypatch):
    view, snapshot = graph(qtbot, tmp_path, [PipelineNode("job", "Title", "job", "Status")])
    original_height = view._items["job"].rect().height()
    body = "A long note with multiple words " * 6 + "\nSecond line"
    monkeypatch.setattr(QInputDialog, "getMultiLineText", lambda *a, **k: (body, True))
    view._request_node_action(view._items["job"].node, "edit_node_note")
    view.set_snapshot(snapshot)
    item = view._items["job"]
    note = next(child for child in item.childItems() if isinstance(child, QGraphicsTextItem))
    assert note.toPlainText() == body
    assert item.rect().height() > original_height
    assert note.pos().y() == 30
    assert note.boundingRect().width() <= 166
    monkeypatch.setattr(QInputDialog, "getMultiLineText", lambda *a, **k: ("", True))
    view._request_node_action(item.node, "edit_node_note")
    assert view._items["job"].rect().height() == original_height


def test_new_pipeline_node_does_not_overlap_saved_job_position(qtbot, tmp_path):
    source = PipelineNode("source", "Images", "source")
    job = PipelineNode("job", "Completed", "job")
    view, _ = graph(qtbot, tmp_path, [source, job])
    view.set_snapshot(
        LayerPipelineSnapshot(
            "project", "layer",
            (PipelineLane("lane", "Lane", (source, PipelineNode("dataset", "Dataset", "dataset"), job), ()),),
        )
    )

    assert not view._items["dataset"].sceneBoundingRect().intersects(view._items["job"].sceneBoundingRect())


def test_colliding_saved_positions_are_separated_on_rebuild(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "graph.ini"), QSettings.Format.IniFormat)
    view = PipelineGraphView(settings)
    qtbot.addWidget(view)
    view.resize(850, 400)
    snapshot = LayerPipelineSnapshot("project", "layer", (
        PipelineLane("lane", "Lane", (
            PipelineNode("source", "Images", "source", representation_id="source"),
            PipelineNode("cif", "CIF", "vector", representation_id="cif"),
        ), (("source", "cif"),)),
    ))
    # A prior arrangement whose two cards overlap, e.g. after a step changed the
    # pipeline. The first card keeps its spot and the colliding one is nudged.
    settings.setValue("layer-manager/project/layer/node/source", QPointF(300, 100))
    settings.setValue("layer-manager/project/layer/node/cif", QPointF(320, 104))
    view.set_snapshot(snapshot)
    source, cif = view._items["source"], view._items["cif"]
    assert source.pos() == QPointF(300, 100)
    assert not source.sceneBoundingRect().intersects(cif.sceneBoundingRect())


def test_automatic_layout_places_parallel_jobs_in_one_column(qtbot, tmp_path):
    view, snapshot = graph(qtbot, tmp_path, [
        PipelineNode("source", "Images", "source"),
        PipelineNode("job-a", "First job", "job"),
        PipelineNode("job-b", "Second job", "job"),
        PipelineNode("cif-b", "Second CIF", "vector"),
        PipelineNode("cif-a", "First CIF", "vector"),
    ], [("source", "job-a"), ("source", "job-b"), ("job-a", "cif-a"), ("job-b", "cif-b")])
    items = view._items
    assert items["source"].x() < items["job-a"].x() == items["job-b"].x() < items["cif-a"].x() == items["cif-b"].x()
    assert items["job-a"].y() < items["job-b"].y()
    assert items["cif-a"].y() < items["cif-b"].y()
    assert not items["job-a"].sceneBoundingRect().intersects(items["job-b"].sceneBoundingRect())
    initial = items["job-b"].pos()
    view.set_snapshot(snapshot)
    assert view._items["job-b"].pos() == initial
    assert view._settings.value(view._key("node/job-b")) is None


def test_layout_keeps_pipeline_readable_when_a_result_feeds_a_later_run(qtbot, tmp_path):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("source", "Images", "source"),
        PipelineNode("binary", "Binary images", "binary"),
        PipelineNode("dataset", "Dataset", "dataset"),
        PipelineNode("inference", "Repeat inference", "job"),
    ], [("source", "binary"), ("binary", "dataset"), ("dataset", "inference"), ("inference", "binary")])
    items = view._items
    assert items["source"].x() < items["binary"].x() < items["dataset"].x() < items["inference"].x()


def test_arrange_button_resets_saved_positions_on_current_layer(qtbot, tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "dialog.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(
        "kraken_manager.presentation.qt.layer_management_parts.layer_manager_dialog.QSettings",
        lambda *_: settings,
    )
    dialog = LayerManagerDialog("layout-test")
    qtbot.addWidget(dialog)
    layer_id = "layer"
    view = dialog.graph
    snapshot = LayerPipelineSnapshot(dialog.project_id, layer_id, (
        PipelineLane("lane", "Lane", (
            PipelineNode("source", "Images", "source"),
            PipelineNode("cif", "CIF", "vector"),
        ), (("source", "cif"),)),
    ))
    dialog.set_pipeline(snapshot)
    dialog.show()
    button = dialog.arrange_button
    viewport = view.viewport()
    assert view.mapTo(dialog, QPoint()).y() == dialog.layer_list.mapTo(dialog, QPoint()).y()
    assert button.geometry().top() == 8
    assert button.mapTo(dialog, button.rect().bottomRight()).y() > viewport.mapTo(dialog, QPoint()).y()
    right_margin = view.mapTo(dialog, view.rect().topRight()).x() - button.mapTo(dialog, button.rect().topRight()).x()
    assert 8 <= right_margin <= 32
    assert dialog.childAt(button.mapTo(dialog, button.rect().center())) is button
    view._items["cif"].setPos(2500, 1000)
    dialog.set_pipeline(snapshot)
    assert view._items["cif"].pos() == QPointF(2500, 1000)
    geometry = button.geometry()
    view.horizontalScrollBar().setValue(200)
    view.verticalScrollBar().setValue(200)
    view.scale(1.15, 1.15)
    assert button.geometry() == geometry
    dialog.resize(dialog.width() - 100, dialog.height())
    assert view.mapTo(dialog, view.rect().topRight()).x() - button.mapTo(dialog, button.rect().topRight()).x() == right_margin
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    assert view._items["cif"].x() > view._items["source"].x()
    assert view._items["cif"].x() < 500
    dialog.set_pipeline(snapshot)
    assert view._items["cif"].x() < 500


@pytest.mark.parametrize("state, present", [("waiting_for_user", True), ("succeeded", False)])
def test_continue_menu_dispatch(qtbot, tmp_path, monkeypatch, state, present):
    view, _ = graph(qtbot, tmp_path, [PipelineNode(
        "job", "Title", "job", state=state, details={"job_id": "job"},
    )])
    observed = []
    view.nodeActionRequested.connect(lambda node, action: observed.append(action))

    def choose(menu, _pos):
        action = next((a for a in menu.actions() if a.text() == "Продолжить выполнение"), None)
        assert (action is not None) == present
        return action

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["job"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))
    assert observed == (["continue_pipeline_step"] if present else [])


def test_cif_menu_offers_removal(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("cif-id", "CIF — Исходные изображения", "vector", representation_id="cif-id"),
    ])
    observed = []
    view.nodeActionRequested.connect(lambda node, action: observed.append((node.node_id, action)))

    def choose(menu, _pos):
        labels = [action.text() for action in menu.actions()]
        assert labels.count("Удалить") == 1
        assert "Удалить блок CIF из проекта" not in labels
        assert "Архивировать" not in labels
        return next(action for action in menu.actions() if action.text() == "Удалить")

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["cif-id"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))
    assert observed == [("cif-id", "archive_representation")]


def test_source_menu_shows_single_unified_delete(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("images", "Исходные изображения", "source", representation_id="images"),
    ])
    observed = []
    view.nodeActionRequested.connect(lambda node, action: observed.append((node.node_id, action)))

    def choose(menu, _pos):
        labels = [action.text() for action in menu.actions()]
        assert labels.count("Удалить") == 1
        assert "Удалить слой изображений из проекта" not in labels
        assert "Архивировать" not in labels
        return next(action for action in menu.actions() if action.text() == "Удалить")

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["images"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))
    assert observed == [("images", "archive_representation")]


def test_card_menu_without_representation_has_no_delete(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("source", "Исходные изображения", "source"),
    ])

    def choose(menu, _pos):
        labels = [action.text() for action in menu.actions()]
        assert "Удалить" not in labels
        return None

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["source"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))


def test_dataset_menu_offers_editing(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("job:dataset", "Выборка Contour", "dataset", state="succeeded", details={"job_id": "job"}),
    ])
    observed = []
    view.nodeActionRequested.connect(lambda node, action: observed.append((node.node_id, action)))

    def choose(menu, _pos):
        labels = [action.text() for action in menu.actions()]
        assert "Изменить выборку" in labels
        return next(action for action in menu.actions() if action.text() == "Изменить выборку")

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["job:dataset"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))
    assert observed == [("job:dataset", "edit_dataset")]


def test_dataset_edit_is_offered_only_for_dataset_nodes(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("source", "Images", "source"),
        PipelineNode("job", "Создание выборки", "job", details={"job_id": "job"}),
        PipelineNode("cif", "CIF", "vector", representation_id="cif"),
    ])

    labels: list = []

    def collect(menu, _pos):
        labels.append([action.text() for action in menu.actions()])
        return None

    monkeypatch.setattr(QMenu, "exec", collect)
    for node_id in ("source", "job", "cif"):
        view._items[node_id].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))
    assert all("Изменить выборку" not in shown for shown in labels)
    assert len(labels) == 3


def test_cif_removal_archives_representation_and_refreshes_board(monkeypatch):
    controller = ArchiveLayerRepresentationMixin()
    controller._project_id = "project"
    controller._workspace = object()
    controller._layer_dialog = SimpleNamespace(set_pipeline=lambda snapshot: refreshed.append(snapshot))
    controller.session = SimpleNamespace(principal="actor")
    representation = SimpleNamespace(id="cif-id", name="CIF — Исходные изображения")
    controller.service = SimpleNamespace(
        get_project=lambda _id: "project",
        get_layer=lambda *_args: SimpleNamespace(id="layer"),
        get_representation=lambda *_args, **_kwargs: representation,
        archive_representation=lambda **kwargs: archived.append(kwargs),
    )
    controller._error = pytest.fail
    refreshed = []
    archived = []
    controller._load_representations = lambda *_args: None
    controller._pipeline_snapshot = lambda *_args: "updated board"
    prompts = []

    def confirm(_parent, title, message):
        prompts.append((title, message))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)
    controller._archive_layer_representation(
        "layer", PipelineNode("cif-id", representation.name, "vector", representation_id="cif-id"),
    )
    assert archived[0]["representation"] is representation
    assert refreshed == ["updated board"]
    assert prompts[0][0] == "Удалить"


def test_delete_pipeline_step_writes_a_profile(tmp_path, monkeypatch):
    from kraken_core.frame_matrix import profiling

    monkeypatch.setattr(profiling, "_config", None)
    (tmp_path / "kraken.ini").write_text("[profiling]\npipeline_step_removal = true\n", encoding="utf-8")
    profiling.configure(tmp_path)
    controller = LayerManagerActionMixin()
    controller._project_id = "project"
    controller.session = SimpleNamespace(principal="actor")
    controller._layer_dialog = SimpleNamespace(set_pipeline=lambda snapshot: refreshed.append(snapshot))
    controller._pipeline_snapshot = lambda *_args: "updated board"
    controller._error = pytest.fail
    removed = []

    def remove_layer_pipeline_action(**kwargs):
        removed.append(kwargs)

    controller.service = SimpleNamespace(
        plugin_jobs=lambda: [],
        remove_layer_pipeline_action=remove_layer_pipeline_action,
    )
    refreshed = []
    node = PipelineNode(
        "step",
        "Step",
        "operation",
        details={"pipeline_event_id": "event-1", "deletable": True},
    )

    controller._layer_manager_action("layer", node, "delete_pipeline_step")

    report = (tmp_path / "profiling.log").read_text(encoding="utf-8")
    assert report.count("[pipeline_step_removal]") == 1
    assert "remove_layer_pipeline_action" in report
    assert removed[0]["action_event_id"] == "event-1"
    assert refreshed == ["updated board"]


def test_continue_partial_remote_job_reopens_contour():
    controller = LayerManagerActionMixin()
    controller._project_id = "project"
    job = SimpleNamespace(
        id="job",
        project_id="project",
        layer_id="layer",
        capability="frames.vectorize.v1",
        state=SimpleNamespace(value="partial"),
    )
    launched = []
    controller.service = SimpleNamespace(
        plugin_job=lambda *_args: job,
        is_remote_project=lambda _project_id: True,
    )
    controller.agent_runtime = SimpleNamespace(
        interactive_registry=lambda _capability: "contour",
        execution_registry=lambda _capability: "headless",
    )
    controller._action_availability = lambda _action: (True, "")
    controller._error = pytest.fail
    controller.import_partial_agent_job = lambda _job: pytest.fail("partial continue must not import")
    controller._run_remote_interactive_job = lambda *args, **kwargs: launched.append((args, kwargs))
    controller._layer_manager_action(
        "layer", PipelineNode("job", "Step", "job", details={"job_id": "job"}), "continue_pipeline_step"
    )
    assert launched == [((job,), {"registry": "contour"})]


def test_continue_opens_existing_waiting_job():
    controller = LayerManagerActionMixin()
    controller._project_id = "project"
    job = SimpleNamespace(id="job", project_id="project", layer_id="layer", state=SimpleNamespace(value="waiting_for_user"))
    controller.service = SimpleNamespace(plugin_job=lambda *_args: job, is_remote_project=lambda _: False)
    controller._action_availability = lambda _: (True, "")
    controller._error = pytest.fail
    calls = []
    controller.launch_selected_work = lambda *args: calls.append(args)
    controller._layer_manager_action("layer", PipelineNode("job", "Step", "job", details={"job_id": "job"}), "continue_pipeline_step")
    assert calls == [("job", job)]


PREPARE_LABEL = "Подготовить выборку в Contour"
PREPARE_HINT = "Выберите данное действие с одного из блоков CIF"


def _prepare_action(menu):
    return next((action for action in menu.actions() if action.text() == PREPARE_LABEL), None)


def test_cif_menu_offers_prepare_dataset(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("cif-id", "CIF — Исходные изображения", "vector", representation_id="cif-id"),
    ])
    observed = []
    view.nodeActionRequested.connect(lambda node, action: observed.append((node.node_id, action)))

    def choose(menu, _pos):
        action = _prepare_action(menu)
        assert action is not None and action.isEnabled()
        return action

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["cif-id"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))
    assert observed == [("cif-id", "prepare_dataset")]


def test_source_menu_disables_prepare_dataset_with_multiple_cifs(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("images", "Исходные изображения", "source", representation_id="images"),
        PipelineNode("cif-a", "CIF — первая разметка", "vector", representation_id="cif-a"),
        PipelineNode("cif-b", "CIF — вторая разметка", "vector", representation_id="cif-b"),
    ])

    def choose(menu, _pos):
        action = _prepare_action(menu)
        assert action is not None, "пункт должен оставаться видимым"
        assert not action.isEnabled()
        assert action.toolTip() == PREPARE_HINT
        return None

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["images"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))

    def choose_cif(menu, _pos):
        action = _prepare_action(menu)
        assert action is not None and action.isEnabled()
        return None

    monkeypatch.setattr(QMenu, "exec", choose_cif)
    view._items["cif-a"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))


def test_source_menu_keeps_prepare_enabled_with_single_cif(qtbot, tmp_path, monkeypatch):
    view, _ = graph(qtbot, tmp_path, [
        PipelineNode("images", "Исходные изображения", "source", representation_id="images"),
        PipelineNode("cif-a", "CIF — первая разметка", "vector", representation_id="cif-a"),
        PipelineNode("missing-a", "CIF — пропавшая разметка", "missing"),
    ])

    def choose(menu, _pos):
        action = _prepare_action(menu)
        assert action is not None and action.isEnabled()
        assert action.toolTip() != PREPARE_HINT
        return None

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["images"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))

    def choose_missing(menu, _pos):
        assert _prepare_action(menu) is None
        return None

    monkeypatch.setattr(QMenu, "exec", choose_missing)
    view._items["missing-a"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))


def test_prepare_dataset_disabled_only_in_own_lane(qtbot, tmp_path, monkeypatch):
    source = PipelineNode("images", "Исходные изображения", "source", representation_id="images")
    cif_a = PipelineNode("cif-a", "CIF — первая разметка", "vector", representation_id="cif-a")
    cif_b = PipelineNode("cif-b", "CIF — вторая разметка", "vector", representation_id="cif-b")
    settings = QSettings(str(tmp_path / "graph.ini"), QSettings.Format.IniFormat)
    view = PipelineGraphView(settings)
    qtbot.addWidget(view)
    view.resize(850, 400)
    view.set_snapshot(LayerPipelineSnapshot("project", "layer", (
        PipelineLane("lane", "Lane", (source, cif_a), (("images", "cif-a"),)),
        PipelineLane("lane-2", "Lane 2", (cif_b,), ()),
    )))
    view.show()

    def choose(menu, _pos):
        action = _prepare_action(menu)
        assert action is not None and action.isEnabled()
        return None

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["images"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))

    view.set_snapshot(LayerPipelineSnapshot("project", "layer", (
        PipelineLane("lane", "Lane", (source, cif_a, cif_b), (("images", "cif-a"), ("images", "cif-b"))),
    )))

    def choose_after(menu, _pos):
        action = _prepare_action(menu)
        assert action is not None and not action.isEnabled()
        assert action.toolTip() == PREPARE_HINT
        return None

    monkeypatch.setattr(QMenu, "exec", choose_after)
    view._items["images"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))


def test_source_prepare_dataset_hidden_without_permission_even_with_cifs(qtbot, tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "graph.ini"), QSettings.Format.IniFormat)
    view = PipelineGraphView(settings, action_availability=lambda _code: (False, "Недостаточно прав"))
    qtbot.addWidget(view)
    view.resize(850, 400)
    view.set_snapshot(LayerPipelineSnapshot("project", "layer", (
        PipelineLane("lane", "Lane", (
            PipelineNode("images", "Исходные изображения", "source", representation_id="images"),
            PipelineNode("cif-a", "CIF — первая разметка", "vector", representation_id="cif-a"),
            PipelineNode("cif-b", "CIF — вторая разметка", "vector", representation_id="cif-b"),
        ), ()),
    )))
    view.show()

    def choose(menu, _pos):
        action = _prepare_action(menu)
        assert action is not None and not action.isVisible(), "без прав пункт скрыт, даже когда CIF несколько"
        return None

    monkeypatch.setattr(QMenu, "exec", choose)
    view._items["images"].contextMenuEvent(SimpleNamespace(screenPos=lambda: QPoint()))


def test_prepare_dataset_action_pins_vector_id_from_cif_node(monkeypatch):
    submitted: list = []
    recorded: list = []
    controller = LayerManagerActionMixin()
    controller._project_id = "project"
    controller.session = SimpleNamespace(principal="actor")
    controller._action_availability = lambda _action: (True, "")
    controller._action_requirement = lambda _action: ("contour", "frames.dataset.prepare.v1", "interactive")
    controller._error = pytest.fail
    controller._layer_dialog = None
    controller.shell = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *_a: None))
    controller._ensure_agent_source_ready = lambda **_kwargs: True
    vector_node = PipelineNode("cif-id", "CIF — Исходные изображения", "vector", representation_id="cif-id")
    source_node = PipelineNode("images", "Исходные изображения", "source", representation_id="images")
    controller._pipeline_snapshot = lambda *_args: SimpleNamespace(
        lanes=[SimpleNamespace(lane_id="source-rep", nodes=(vector_node, source_node))]
    )
    controller.service = SimpleNamespace(record_layer_pipeline_action=lambda **kwargs: recorded.append(kwargs))
    controller._submit_agent_action = lambda **kwargs: (submitted.append(kwargs) or SimpleNamespace(id="job-1"))

    controller._layer_manager_action("layer", vector_node, "prepare_dataset")
    assert submitted[0]["parameters"]["vector_representation_id"] == "cif-id"
    assert submitted[0]["source_representation_id"] == "source-rep"
    assert recorded[0]["parameters"]["vector_representation_id"] == "cif-id"

    submitted.clear()
    recorded.clear()
    controller._layer_manager_action("layer", source_node, "prepare_dataset")
    assert "vector_representation_id" not in submitted[0]["parameters"]
    assert "vector_representation_id" not in recorded[0]["parameters"]
