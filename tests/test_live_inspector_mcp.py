"""Live MCP must route to a selected process and show observed UI state."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow, QPushButton

from kraken_inspector.live_client import LiveClient
from kraken_inspector.live_host import LiveControlHost
from kraken_inspector.live_mcp import LiveMCP, serve_live


def _call_with_events(app: QApplication, operation):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(operation)
        for _ in range(200):
            app.processEvents()
            if future.done():
                return future.result()
            QTest.qWait(5)
        return future.result(timeout=2)


def _tool(name: str, arguments: dict, request_id: int = 1) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def test_live_mcp_has_no_process_lifecycle_tools() -> None:
    input_stream = io.BytesIO(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n')
    output_stream = io.BytesIO()
    serve_live(LiveMCP(LiveClient()), input_stream, output_stream)
    response = json.loads(output_stream.getvalue())
    names = {item["name"] for item in response["result"]["tools"]}
    assert {"list_windows", "inspect_window", "perform_action", "capture_screenshot", "wait_for_ui"} == names


def test_live_entrypoint_serves_stdio_without_starting_hub() -> None:
    request = b'{"jsonrpc":"2.0","id":1,"method":"initialize"}\n'
    process = subprocess.run(
        [sys.executable, "-m", "kraken_inspector.live_main"],
        input=request,
        capture_output=True,
        timeout=10,
        check=True,
    )
    response = json.loads(process.stdout)
    assert response["result"]["serverInfo"]["name"] == "kraken-live"


def test_malformed_tool_value_returns_error_without_killing_server() -> None:
    mcp = LiveMCP(LiveClient())
    response = mcp.dispatch(_tool("wait_for_ui", {"window_id": "bad|w0", "text": "ready", "timeout": None}))
    assert response["result"]["isError"] is True
    assert mcp.dispatch({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}


def test_invalid_json_rpc_message_does_not_end_stream() -> None:
    input_stream = io.BytesIO(b'[]\n{"jsonrpc":"2.0","id":2,"method":"ping"}\n')
    output_stream = io.BytesIO()
    serve_live(LiveMCP(LiveClient()), input_stream, output_stream)
    responses = [json.loads(line) for line in output_stream.getvalue().splitlines()]
    assert responses[0]["error"]["code"] == -32600
    assert responses[1]["result"] == {}


def test_live_mcp_action_targets_inspected_window_and_reports_observation(tmp_path, qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    window.setWindowTitle("Working Hub")
    button = QPushButton("Open", window)
    button.setObjectName("openButton")
    window.setCentralWidget(button)
    button.clicked.connect(lambda: button.setText("Opened"))
    qtbot.addWidget(window)
    window.show()
    host = LiveControlHost("hub", tmp_path)
    host.enable()
    try:
        mcp = LiveMCP(LiveClient(tmp_path))
        listed = _call_with_events(app, lambda: mcp.dispatch(_tool("list_windows", {})))
        windows = listed["result"]["structuredContent"]["windows"]
        target_window = next(item for item in windows if item["title"] == "Working Hub")
        inspected = _call_with_events(
            app, lambda: mcp.dispatch(_tool("inspect_window", {"window_id": target_window["id"]}, 2))
        )
        nodes = inspected["result"]["structuredContent"]["nodes"]
        element_id = next(node["id"] for node in nodes if node["object_name"] == "openButton")
        action = _call_with_events(
            app, lambda: mcp.dispatch(_tool("perform_action", {"element_id": element_id, "action": "click"}, 3))
        )
        result = action["result"]["structuredContent"]
        assert result["dispatched"] is True
        assert result["business_outcome_verified"] is False
        assert any(node["text"] == "Opened" for node in result["observed_after"]["nodes"])
    finally:
        host.close()


def test_stale_element_cannot_click_replacement_window_with_same_title(tmp_path, qtbot) -> None:
    app = QApplication.instance()
    first = QMainWindow()
    first.setWindowTitle("Same title")
    old_button = QPushButton("Save", first)
    first.setCentralWidget(old_button)
    qtbot.addWidget(first)
    first.show()
    host = LiveControlHost("hub", tmp_path)
    host.enable()
    try:
        mcp = LiveMCP(LiveClient(tmp_path))
        listed = _call_with_events(app, lambda: mcp.dispatch(_tool("list_windows", {})))
        window_id = next(
            window["id"]
            for window in listed["result"]["structuredContent"]["windows"]
            if window["title"] == "Same title"
        )
        inspected = _call_with_events(app, lambda: mcp.dispatch(_tool("inspect_window", {"window_id": window_id})))
        element_id = next(
            node["id"] for node in inspected["result"]["structuredContent"]["nodes"] if node["text"] == "Save"
        )
        first.close()
        app.processEvents()
        replacement = QMainWindow()
        replacement.setWindowTitle("Same title")
        new_button = QPushButton("Save", replacement)
        replacement.setCentralWidget(new_button)
        qtbot.addWidget(replacement)
        clicked = []
        new_button.clicked.connect(lambda: clicked.append(True))
        replacement.show()
        stale_window = _call_with_events(app, lambda: mcp.dispatch(_tool("inspect_window", {"window_id": window_id})))
        assert stale_window["result"]["isError"] is True
        response = _call_with_events(
            app, lambda: mcp.dispatch(_tool("perform_action", {"element_id": element_id, "action": "click"}))
        )
        assert response["result"]["isError"] is True
        assert clicked == []
    finally:
        host.close()


def test_window_and_element_survive_qt_index_change_when_popup_opens() -> None:
    class ReorderingClient:
        def __init__(self) -> None:
            self.windows = [self.window("w0")]
            self.action_id = None

        @staticmethod
        def window(window_id: str) -> dict:
            return {
                "id": window_id,
                "instance_id": "stable-window",
                "title": "NeuralImage",
                "nodes": [
                    {
                        "id": f"{window_id}:0/0",
                        "instance_id": "stable-button",
                        "class": "QPushButton",
                        "object_name": "refresh",
                        "text": "Refresh",
                        "visible": True,
                        "enabled": True,
                    }
                ],
            }

        def request(self, _process_id: str, payload: dict) -> dict:
            if payload["op"] == "action":
                self.action_id = payload["id"]
                return {"ok": True}
            return {"windows": self.windows}

    client = ReorderingClient()
    mcp = LiveMCP(client)
    inspected = mcp.dispatch(_tool("inspect_window", {"window_id": "process|w0@stable-window"}))
    element_id = inspected["result"]["structuredContent"]["nodes"][0]["id"]
    client.windows = [
        {"id": "w0", "instance_id": "popup", "title": "", "nodes": []},
        client.window("w1"),
    ]
    action = mcp.dispatch(_tool("perform_action", {"element_id": element_id, "action": "click"}))
    assert action["result"]["structuredContent"]["dispatched"] is True
    assert client.action_id == "w1:0/0"
    assert action["result"]["structuredContent"]["observed_after"]["id"] == "process|w1@stable-window"
