"""Hub passes the live session context only to supported plugin launches."""

from __future__ import annotations

from kraken_core.plugins import PluginExecutable, PluginMetadata
from kraken_hub.composition import app as hub_app


def test_managed_contour_receives_live_context_without_mutating_hub_environment(tmp_path, monkeypatch) -> None:
    executable = tmp_path / "Contour.exe"
    executable.touch()
    plugin = PluginMetadata(
        id="contour", display_name="Contour", executables={"windows": PluginExecutable(path=str(executable))}
    )
    monkeypatch.setattr("kraken_core.plugins.current_platform", lambda: "windows")
    monkeypatch.setattr("kraken_hub.infrastructure.agent.launch.current_platform", lambda: "windows")
    monkeypatch.setattr(hub_app, "workspace_root", lambda: tmp_path)
    captured = {}
    monkeypatch.setattr(hub_app.subprocess, "Popen", lambda _cmd, **kwargs: captured.update(kwargs) or object())

    hub_app.launch_plugin(plugin, live_environment={"KRAKEN_LIVE_MCP_SESSION": "session-1"})
    assert captured["env"]["KRAKEN_LIVE_MCP_SESSION"] == "session-1"
    assert "KRAKEN_LIVE_MCP_SESSION" not in hub_app.os.environ


def test_other_plugin_does_not_receive_live_context(tmp_path, monkeypatch) -> None:
    executable = tmp_path / "Other.exe"
    executable.touch()
    plugin = PluginMetadata(
        id="other", display_name="Other", executables={"windows": PluginExecutable(path=str(executable))}
    )
    monkeypatch.setattr("kraken_core.plugins.current_platform", lambda: "windows")
    monkeypatch.setattr("kraken_hub.infrastructure.agent.launch.current_platform", lambda: "windows")
    monkeypatch.setattr(hub_app, "workspace_root", lambda: tmp_path)
    captured = {}
    monkeypatch.setattr(hub_app.subprocess, "Popen", lambda _cmd, **kwargs: captured.update(kwargs) or object())

    hub_app.launch_plugin(plugin, live_environment={"KRAKEN_LIVE_MCP_SESSION": "session-1"})
    assert captured["env"] is None
