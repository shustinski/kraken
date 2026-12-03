"""The development bridge must drive actual Qt events through a local socket."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from uuid import uuid4

from PyQt6.QtNetwork import QLocalSocket
from PyQt6.QtCore import QDateTime, QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QDateTimeEdit,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollBar,
    QWidget,
)

from kraken_inspector.bridge import InspectorBridge


def _request(app: QApplication, name: str, payload: dict) -> dict:
    socket = QLocalSocket()
    socket.connectToServer(name)
    assert socket.waitForConnected(1000)
    socket.write(json.dumps(payload).encode() + b"\n")
    socket.flush()
    for _ in range(200):
        app.processEvents()
        if socket.canReadLine():
            return json.loads(bytes(socket.readLine()))
        QTest.qWait(10)
    raise AssertionError("bridge did not respond")


def test_bridge_discovers_and_clicks_a_real_button(qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    button = QPushButton("Create", window)
    button.setObjectName("createButton")
    window.setCentralWidget(button)
    qtbot.addWidget(window)
    window.show()
    clicks = []
    button.clicked.connect(lambda: clicks.append(True))
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        denied = _request(app, name, {"token": "wrong", "op": "inspect"})
        assert denied["error"] == "unauthorized"
        result = _request(app, name, {"token": "secret", "op": "inspect"})
        nodes = result["windows"][0]["nodes"]
        target = next(node for node in nodes if node["object_name"] == "createButton")
        assert target["text"] == "Create"
        assert target["enabled"] and target["visible"]
        obsolete = _request(app, name, {
            "token": "secret", "op": "action", "id": target["id"],
            "instance_id": "old-widget", "action": "click",
        })
        assert obsolete["error"] == "element_changed"
        assert not clicks
        action = _request(app, name, {"token": "secret", "op": "action", "id": target["id"], "action": "click"})
        assert action["ok"]
        assert clicks == [True]
        stale = _request(app, name, {"token": "secret", "op": "action", "id": "w999:0", "action": "click"})
        assert stale["error"] == "element_not_found"
    finally:
        bridge.close()


def test_bridge_requires_unique_endpoint(qtbot) -> None:
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        try:
            InspectorBridge(name, "other")
        except RuntimeError:
            pass
        else:
            raise AssertionError("second bridge stole first endpoint")
    finally:
        bridge.close()


def test_live_bridge_rejects_requests_after_revocation(qtbot) -> None:
    app = QApplication.instance()
    name = f"kraken-inspector-test-{uuid4().hex}"
    enabled = [True]
    bridge = InspectorBridge(name, "secret", active=lambda: enabled[0])
    try:
        assert "windows" in _request(app, name, {"token": "secret", "op": "inspect"})
        enabled[0] = False
        assert _request(app, name, {"token": "secret", "op": "inspect"})["error"] == "disabled"
    finally:
        bridge.close()


def test_bridge_scrolls_visible_scrollbar(qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    scrollbar = QScrollBar(Qt.Orientation.Horizontal, window)
    scrollbar.setObjectName("graphHorizontalScroll")
    scrollbar.setRange(0, 100)
    window.setCentralWidget(scrollbar)
    qtbot.addWidget(window)
    window.show()
    bridge = InspectorBridge(f"kraken-inspector-test-{uuid4().hex}", "secret")
    try:
        node = next(
            node
            for node in bridge._dispatch({"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
            if node["object_name"] == "graphHorizontalScroll"
        )
        result = bridge._dispatch(
            {"token": "secret", "op": "action", "id": node["id"], "action": "scroll", "value": "25"}
        )
        assert result["scheduled"] is True
        app.processEvents()
        assert scrollbar.value() == 25
    finally:
        bridge.close()


def test_bridge_sets_valid_date_time_for_report_filter(qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    editor = QDateTimeEdit(QDateTime(2026, 11, 1, 8, 0), window)
    editor.setObjectName("reportStart")
    editor.setDisplayFormat("dd.MM.yyyy HH:mm")
    window.setCentralWidget(editor)
    qtbot.addWidget(window)
    window.show()
    bridge = InspectorBridge(f"kraken-inspector-test-{uuid4().hex}", "secret")
    try:
        node = next(
            node for node in bridge._dispatch({"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
            if node["object_name"] == "reportStart"
        )
        result = bridge._dispatch(
            {"token": "secret", "op": "action", "id": node["id"], "action": "type", "value": "02.12.2026 00:00"}
        )
        assert result["scheduled"] is True
        app.processEvents()
        assert editor.dateTime().toString(editor.displayFormat()) == "02.12.2026 00:00"
        invalid = bridge._dispatch(
            {"token": "secret", "op": "action", "id": node["id"], "action": "type", "value": "invalid"}
        )
        assert invalid["error"] == "unsupported_value"
    finally:
        bridge.close()


def test_queued_click_does_not_run_after_control_is_revoked(qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    button = QPushButton("Save", window)
    window.setCentralWidget(button)
    qtbot.addWidget(window)
    window.show()
    clicked = []
    button.clicked.connect(lambda: clicked.append(True))
    enabled = [True]
    bridge = InspectorBridge(f"kraken-inspector-test-{uuid4().hex}", "secret", active=lambda: enabled[0])
    closed = False
    try:
        node = next(
            node
            for node in bridge._dispatch({"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
            if node["text"] == "Save"
        )
        queued = bridge._dispatch({"token": "secret", "op": "action", "id": node["id"], "action": "click"})
        assert queued["scheduled"] is True
        enabled[0] = False
        bridge.close()
        closed = True
        app.processEvents()
        assert clicked == []
    finally:
        if not closed:
            bridge.close()


def test_menu_action_uses_visible_menu_path(qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    menu = window.menuBar().addMenu("File")
    selected = []
    menu.addAction("New", lambda: selected.append(True))
    qtbot.addWidget(window)
    window.show()
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        nodes = _request(app, name, {"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
        root = next(node for node in nodes if node["class"] == "QAction" and node["text"] == "File")
        child = next(node for node in nodes if node["class"] == "QAction" and node["text"] == "New")
        assert root["visible"]
        assert not child["visible"]
        assert (
            _request(app, name, {"token": "secret", "op": "action", "id": child["id"], "action": "click"})["error"]
            == "element_unavailable"
        )
        assert _request(app, name, {"token": "secret", "op": "action", "id": root["id"], "action": "click"})["ok"]
        app.processEvents()
        nodes = _request(app, name, {"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
        child = next(node for node in nodes if node["class"] == "QAction" and node["text"] == "New")
        assert child["visible"]
        assert _request(app, name, {"token": "secret", "op": "action", "id": child["id"], "action": "click"})["ok"]
        app.processEvents()
        assert selected == [True]
    finally:
        bridge.close()


def test_manual_click_is_recorded_without_inspector_click(qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    button = QPushButton("Save", window)
    window.setCentralWidget(button)
    qtbot.addWidget(window)
    window.show()
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        result = _request(app, name, {"token": "secret", "op": "events"})
        assert any(event["action"] == "click" and event["text"] == "Save" for event in result["events"])
        button_id = next(
            node["id"]
            for node in _request(app, name, {"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
            if node["text"] == "Save"
        )
        _request(app, name, {"token": "secret", "op": "action", "id": button_id, "action": "click"})
        app.processEvents()
        assert _request(app, name, {"token": "secret", "op": "events"})["events"] == []
    finally:
        bridge.close()


def test_password_field_is_not_exposed_or_recorded(qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    password = QLineEdit(window)
    password.setEchoMode(QLineEdit.EchoMode.Password)
    password.setText("private-value")
    window.setCentralWidget(password)
    qtbot.addWidget(window)
    window.show()
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        nodes = _request(app, name, {"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
        field = next(node for node in nodes if node["class"] == "QLineEdit")
        assert field["text"] == "[redacted]" and field["sensitive"]
        assert (
            _request(
                app,
                name,
                {"token": "secret", "op": "action", "id": field["id"], "action": "type", "value": "another-secret"},
            )["error"]
            == "sensitive_field"
        )
        QTest.keyClicks(password, "x")
        assert _request(app, name, {"token": "secret", "op": "events"})["events"] == []
    finally:
        bridge.close()


def test_custom_widget_accepts_point_click(qtbot) -> None:
    app = QApplication.instance()
    points = []

    class Canvas(QWidget):
        def mouseReleaseEvent(self, event) -> None:
            points.append(event.position().toPoint())

    window = QMainWindow()
    canvas = Canvas()
    canvas.resize(200, 100)
    window.setCentralWidget(canvas)
    window.resize(200, 100)
    qtbot.addWidget(window)
    window.show()
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        nodes = _request(app, name, {"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
        target = next(node for node in nodes if node["class"] == "Canvas")
        result = _request(
            app, name, {"token": "secret", "op": "action", "id": target["id"], "action": "click", "x": 0.25, "y": 0.75}
        )
        assert result["ok"]
        app.processEvents()
        assert len(points) == 1
        assert abs(points[0].x() / canvas.width() - 0.25) < 0.05
        assert abs(points[0].y() / canvas.height() - 0.75) < 0.05
    finally:
        bridge.close()


def test_right_click_opens_graphics_view_context_menu(qtbot) -> None:
    app = QApplication.instance()
    positions = []

    class Node(QGraphicsRectItem):
        def contextMenuEvent(self, event) -> None:
            positions.append(event.scenePos())

    window = QMainWindow()
    canvas = QGraphicsView()
    scene = QGraphicsScene(0, 0, 200, 100)
    scene.addItem(Node(0, 0, 200, 100))
    canvas.setScene(scene)
    window.setCentralWidget(canvas)
    window.resize(200, 100)
    qtbot.addWidget(window)
    window.show()
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        nodes = _request(app, name, {"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
        target = next(node for node in nodes if node["class"] == "QGraphicsView")
        response = _request(
            app,
            name,
            {"token": "secret", "op": "action", "id": target["id"], "action": "right_click", "x": 0.25, "y": 0.75},
        )
        assert response["ok"]
        qtbot.waitUntil(lambda: bool(positions), timeout=1000)
        assert len(positions) == 1
        expected = canvas.mapToScene(
            QPoint(int(canvas.viewport().width() * 0.25), int(canvas.viewport().height() * 0.75))
        )
        assert positions[0] == expected
    finally:
        bridge.close()


def test_graphics_view_click_can_extend_selection_with_control(qtbot) -> None:
    app = QApplication.instance()
    modifiers = []

    class Canvas(QGraphicsView):
        def mousePressEvent(self, event):
            modifiers.append(event.modifiers())
            super().mousePressEvent(event)

    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.show()
    name = f"kraken-inspector-test-{uuid4().hex}"
    bridge = InspectorBridge(name, "secret")
    try:
        nodes = _request(app, name, {"token": "secret", "op": "inspect"})["windows"][0]["nodes"]
        target = next(node for node in nodes if node["class"] == "Canvas")
        response = _request(app, name, {
            "token": "secret", "op": "action", "id": target["id"], "action": "click", "modifier": "Ctrl",
        })
        assert response["ok"]
        qtbot.waitUntil(lambda: bool(modifiers))
        assert modifiers == [Qt.KeyboardModifier.ControlModifier]
    finally:
        bridge.close()


def test_cyrillic_input_does_not_crash_qt_process() -> None:
    script = (
        "from PyQt6.QtWidgets import QApplication,QLineEdit\n"
        "from kraken_inspector.bridge import InspectorBridge\n"
        "app=QApplication([])\n"
        "field=QLineEdit()\n"
        "field.show()\n"
        "InspectorBridge._send_event(field,field,'type','тест',0.5,0.5)\n"
        "assert field.text()=='тест',repr(field.text())\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
        capture_output=True,
        timeout=10,
    )
    assert process.returncode == 0, process.stderr.decode("utf-8", errors="replace")
