"""A plugin Qt process must be selectable through the Hub's live MCP session."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow

from kraken_inspector.live_client import LiveClient
from kraken_inspector.live_host import LiveControlHost
from kraken_inspector.live_mcp import LiveMCP


def _call_with_events(app: QApplication, operation):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(operation)
        for _ in range(200):
            app.processEvents()
            if future.done():
                return future.result()
            QTest.qWait(5)
        return future.result(timeout=2)


def _tool(name: str, arguments: dict) -> dict:
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}


def test_hub_and_plugin_windows_are_distinct_processes(tmp_path, qtbot) -> None:
    app = QApplication.instance()
    hub_window = QMainWindow()
    hub_window.setWindowTitle("Hub parent")
    qtbot.addWidget(hub_window)
    hub_window.show()
    hub = LiveControlHost("hub", tmp_path)
    hub.enable()
    script = (
        "from PyQt6.QtCore import QTimer\n"
        "from PyQt6.QtWidgets import QApplication,QMainWindow,QPushButton\n"
        "from kraken_inspector.live_host import plugin_live_control\n"
        "app=QApplication([])\n"
        "window=QMainWindow()\n"
        "window.setWindowTitle('Contour child')\n"
        "button=QPushButton('Open',window)\n"
        "button.setObjectName('childOpenButton')\n"
        "button.clicked.connect(lambda: button.setText('Opened'))\n"
        "window.setCentralWidget(button)\n"
        "window.show()\n"
        "QTimer.singleShot(3000, app.quit)\n"
        "with plugin_live_control('contour'):\n"
        " print('READY', flush=True)\n"
        " app.exec()\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", **hub.environment())
    child = subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip() == b"READY"
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(LiveClient(tmp_path).list_targets)
            for _ in range(200):
                app.processEvents()
                if future.done():
                    break
                QTest.qWait(5)
            targets = future.result(timeout=2)
        by_kind = {target["kind"]: target for target in targets}
        assert by_kind["hub"]["pid"] == os.getpid()
        assert by_kind["contour"]["pid"] != os.getpid()
        assert any(window["title"] == "Contour child" for window in by_kind["contour"]["windows"])
        assert all(window["title"] != "Contour child" for window in by_kind["hub"]["windows"])
        mcp = LiveMCP(LiveClient(tmp_path))
        listed = _call_with_events(app, lambda: mcp.dispatch(_tool("list_windows", {})))
        window_id = next(
            window["id"]
            for window in listed["result"]["structuredContent"]["windows"]
            if window["title"] == "Contour child"
        )
        inspected = _call_with_events(app, lambda: mcp.dispatch(_tool("inspect_window", {"window_id": window_id})))
        nodes = inspected["result"]["structuredContent"]["nodes"]
        element_id = next(node["id"] for node in nodes if node["object_name"] == "childOpenButton")
        action = _call_with_events(
            app, lambda: mcp.dispatch(_tool("perform_action", {"element_id": element_id, "action": "click"}))
        )
        assert any(
            node["text"] == "Opened" for node in action["result"]["structuredContent"]["observed_after"]["nodes"]
        )
    finally:
        try:
            child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.communicate(timeout=5)
        hub.close()
