from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsPolygonItem, QGraphicsRectItem, QGraphicsSimpleTextItem

from kraken_manager.domain.identity import ProjectRole
from kraken_manager.domain.roles import CATALOG
from kraken_manager.presentation.qt.assignment_graph import AssignmentGraphView


def test_creator_and_actual_assignments_are_shown_and_selectable(qtbot):
    view = AssignmentGraphView()
    qtbot.addWidget(view)
    view.resize(720, 500)
    selected = []
    roles = (ProjectRole.SEWER, ProjectRole.CORRECTOR)
    view.rebuild(
        [("member", role, "creator") for role in (*roles, ProjectRole.VIEWER)]
        + [("creator", role, "creator") for role in ProjectRole],
        {"creator": "Мария", "member": "Иван"},
        "creator",
        lambda person, role: selected.append((person, role)),
    )
    view.show()
    items = view.scene().items()
    labels = [item for item in items if isinstance(item, QGraphicsSimpleTextItem)]
    blocks = [item for item in items if isinstance(item, QGraphicsRectItem)]
    assert len(blocks) == 3
    assert min(blocks, key=lambda item: item.y()).toolTip().startswith("Мария")
    assert sum(isinstance(item, QGraphicsPolygonItem) for item in items) == 2
    for role in roles:
        label = next(item for item in labels if item.text() == CATALOG.roles[role.value].title)
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=view.mapFromScene(label.sceneBoundingRect().center())
        )
        assert selected[-1] == ("member", role)
        view.mark_assignment("member", role)
        assert view.scene().selectedItems() == [label.parentItem()]
    view.mark_assignment("member", ProjectRole.VIEWER)
    assert view.scene().selectedItems()[0].toolTip().startswith("Иван")
    view.mark_assignment("creator", ProjectRole.CORRECTOR)
    assert view.scene().selectedItems()[0].toolTip().startswith("Мария")


def test_graph_handles_detached_cycle_self_grant_and_missing_metadata(qtbot):
    view = AssignmentGraphView()
    qtbot.addWidget(view)
    role = ProjectRole.VIEWER
    rows = [("a", role, "b"), ("b", role, "a"), ("c", role, "c"), ("d", role, None)]
    rows.extend((str(index), role, "unlisted") for index in range(80))
    view.rebuild(rows, {}, "creator", lambda *_: None)
    view.resize(360, 380)
    view.show()
    assert view.verticalScrollBar().value() == view.verticalScrollBar().minimum()
    items = view.scene().items()
    assert sum(isinstance(item, QGraphicsPolygonItem) for item in items) == len(rows) - 1
    rectangles = [item.sceneBoundingRect() for item in items if isinstance(item, QGraphicsRectItem)]
    assert all(not left.intersects(right) for i, left in enumerate(rectangles) for right in rectangles[i + 1 :])
    assert view.transform().m11() >= 0.8
    view.rebuild([], {}, None, lambda *_: None)
    assert not view.scene().selectedItems()


def test_parallel_role_grantor_has_a_shared_personal_origin(qtbot):
    view = AssignmentGraphView()
    qtbot.addWidget(view)
    selected = []
    role = ProjectRole.VIEWER
    rows = [
        ("middle", ProjectRole.CORRECTOR, "creator"),
        ("middle", ProjectRole.SEWER, "creator"),
        ("reader", role, "middle"),
    ]
    view.rebuild(rows, {"middle": "Мария"}, "creator", lambda p, r: selected.append((p, r)))
    view.resize(650, 480)
    view.show()
    items = view.scene().items()
    label = next(
        item
        for item in items
        if isinstance(item, QGraphicsSimpleTextItem)
        and item.text() == "Назначил роли: Мария"
        and item.parentItem() is None
    )
    center_y = label.sceneBoundingRect().center().y()
    assert any(isinstance(item, QGraphicsPathItem) and item.path().elementAt(0).y == center_y for item in items)
    creator = next(
        item for item in items if isinstance(item, QGraphicsRectItem) and item.toolTip().startswith("creator\n")
    )
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=view.mapFromScene(creator.sceneBoundingRect().center())
    )
    assert selected == [("creator", None)]
