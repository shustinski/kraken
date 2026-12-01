"""The live client must validate and route to the selected Qt process."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow

from kraken_inspector.bridge import InspectorBridge
from kraken_inspector.live_client import LiveClient
from kraken_inspector.live_registry import LiveRegistry


def _run_with_events(app: QApplication, operation):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(operation)
        for _ in range(200):
            app.processEvents()
            if future.done():
                return future.result()
            QTest.qWait(5)
        return future.result(timeout=2)


def test_client_routes_to_selected_process_and_skips_stale_registration(tmp_path, qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    window.setWindowTitle("Live Hub")
    qtbot.addWidget(window)
    window.show()
    name = f"live-hub-{uuid4().hex}"
    registry = LiveRegistry(tmp_path)
    session = registry.start_hub(name)
    bridge = InspectorBridge(name, session.token)
    stale = registry.register_process("contour", f"missing-{uuid4().hex}")
    try:
        client = LiveClient(tmp_path)
        targets = _run_with_events(app, client.list_targets)
        assert len(targets) == 1
        assert targets[0]["kind"] == "hub"
        assert targets[0]["windows"][0]["title"] == "Live Hub"
        assert stale.process_id not in {target["process_id"] for target in targets}
        result = _run_with_events(app, lambda: client.request(targets[0]["process_id"], {"op": "inspect"}))
        assert result["windows"][0]["title"] == "Live Hub"
    finally:
        bridge.close()
        registry.close()


def test_client_rejects_wrong_capability_without_falling_back(tmp_path, qtbot) -> None:
    app = QApplication.instance()
    window = QMainWindow()
    qtbot.addWidget(window)
    window.show()
    name = f"live-hub-{uuid4().hex}"
    registry = LiveRegistry(tmp_path)
    session = registry.start_hub(name)
    bridge = InspectorBridge(name, session.token)
    path = tmp_path / "current.json"
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    descriptor["token"] = "incorrect"
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    try:
        with pytest.raises(ConnectionError, match="Hub"):
            _run_with_events(app, LiveClient(tmp_path).list_targets)
    finally:
        bridge.close()
        registry.close()
