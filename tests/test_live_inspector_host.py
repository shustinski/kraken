"""Opt-in hosts must expose UI only while the Hub session is enabled."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow

from kraken_inspector.live_client import LiveClient
from kraken_inspector.live_host import LiveControlHost, plugin_live_control, start_plugin_control_from_environment
from kraken_inspector.live_registry import read_live_session


def _with_gui_events(app: QApplication, operation):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(operation)
        for _ in range(200):
            app.processEvents()
            if future.done():
                return future.result()
            QTest.qWait(5)
        return future.result(timeout=2)


def test_hub_enable_plugin_join_and_revoke(tmp_path, qtbot) -> None:
    app = QApplication.instance()
    hub_window = QMainWindow()
    hub_window.setWindowTitle("Working Kraken")
    qtbot.addWidget(hub_window)
    hub_window.show()
    hub = LiveControlHost("hub", tmp_path)
    try:
        with pytest.raises(ConnectionError):
            LiveClient(tmp_path).list_targets()
        hub.enable()
        plugin = LiveControlHost("contour", tmp_path, session_id=hub.session_id)
        plugin.enable()
        try:
            targets = _with_gui_events(app, LiveClient(tmp_path).list_targets)
            assert {target["kind"] for target in targets} == {"hub", "contour"}
            hub.disable()
            with pytest.raises(ConnectionError):
                LiveClient(tmp_path).list_targets()
            assert not plugin.is_enabled
        finally:
            plugin.close()
    finally:
        hub.close()


def test_plugin_starts_only_with_explicit_hub_context(tmp_path, qtbot, monkeypatch) -> None:
    monkeypatch.delenv("KRAKEN_LIVE_MCP_ROOT", raising=False)
    monkeypatch.delenv("KRAKEN_LIVE_MCP_SESSION", raising=False)
    assert start_plugin_control_from_environment("neuralimage") is None

    hub = LiveControlHost("hub", tmp_path)
    hub.enable()
    try:
        for key, value in hub.environment().items():
            monkeypatch.setenv(key, value)
        plugin = start_plugin_control_from_environment("neuralimage")
        assert plugin is not None and plugin.is_enabled
        plugin.close()
    finally:
        hub.close()


def test_plugin_control_scope_unregisters_on_exit(tmp_path, qtbot, monkeypatch) -> None:
    hub = LiveControlHost("hub", tmp_path)
    hub.enable()
    try:
        for key, value in hub.environment().items():
            monkeypatch.setenv(key, value)
        with plugin_live_control("contour") as plugin:
            assert plugin is not None and plugin.is_enabled
        assert not plugin.is_enabled
        targets = [item.kind for item in read_live_session(tmp_path).processes]
        assert targets == ["hub"]
    finally:
        hub.close()


def test_second_hub_cannot_replace_active_session(tmp_path, qtbot) -> None:
    first = LiveControlHost("hub", tmp_path)
    second = LiveControlHost("hub", tmp_path)
    first.enable()
    try:
        with pytest.raises(RuntimeError, match="already"):
            second.enable()
        assert first.is_enabled
    finally:
        first.close()
        second.close()
