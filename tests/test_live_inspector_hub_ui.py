"""The working Hub must offer a visible, off-by-default local control switch."""

from __future__ import annotations

from PyQt6.QtWidgets import QMainWindow

from kraken_inspector.live_host import LiveControlHost
from kraken_hub.presentation.qt.parts.live_control_ui import install_live_control_action, with_live_plugin_context


def test_hub_control_action_enables_and_revokes_session(tmp_path, qtbot) -> None:
    window = QMainWindow()
    window.view_menu = window.menuBar().addMenu("View")
    qtbot.addWidget(window)
    host = LiveControlHost("hub", tmp_path)
    action = install_live_control_action(window, host)
    try:
        assert action.isCheckable()
        assert not action.isChecked()
        assert not host.is_enabled
        action.trigger()
        assert action.isChecked() and host.is_enabled
        assert "включён" in action.text()
        action.trigger()
        assert not action.isChecked() and not host.is_enabled
    finally:
        host.close()


def test_plugin_launcher_receives_context_only_when_control_is_enabled(tmp_path, qtbot) -> None:
    window = QMainWindow()
    window.view_menu = window.menuBar().addMenu("View")
    qtbot.addWidget(window)
    host = LiveControlHost("hub", tmp_path)
    calls = []

    def launch(plugin, **kwargs):
        calls.append(kwargs)
        return object()

    wrapped = with_live_plugin_context(launch, host)
    try:
        wrapped(object(), arguments=("--test",))
        assert calls[-1] == {"arguments": ("--test",)}
        host.enable()
        wrapped(object(), arguments=())
        assert calls[-1]["live_environment"]["KRAKEN_LIVE_MCP_SESSION"] == host.session_id
    finally:
        host.close()
