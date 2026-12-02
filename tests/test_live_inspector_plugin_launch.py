"""Hub passes the live session context only to supported plugin launches."""

from __future__ import annotations

from kraken_core.plugins import PluginExecutable, PluginMetadata
from kraken_hub.composition import app as hub_app
from kraken_hub.infrastructure.remote.parts.submit_plugin_job import SubmitPluginJobMixin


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


def test_interactive_agent_receives_live_context_without_changing_server_token(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    captured = {}

    class FakeWorker:
        def __init__(self, **kwargs):
            self.runner = SimpleNamespace(environment={"KRAKEN_ASSET_TOKEN": "server-token"})

        def run_leased_job(self, job):
            captured["environment"] = dict(self.runner.environment)
            return {"job": job}

    monkeypatch.setattr("kraken_agent.server_worker.ServerAgentWorker", FakeWorker)
    remote = SimpleNamespace(
        base_url="http://127.0.0.1:8080",
        auth=SimpleNamespace(access_token="server-token"),
        data_dir=tmp_path,
        acting_role=None,
        _call=lambda *_args, **_kwargs: {"job": {"id": "job"}},
    )
    result = SubmitPluginJobMixin.run_interactive_job(
        remote,
        "eddaedda-edda-4dda-8dda-eddaeddaedda",
        "7ac493c9-1111-4111-8111-111111111111",
        registry=object(),
        live_environment={"KRAKEN_LIVE_MCP_SESSION": "session-1"},
    )

    assert result == {"job": {"id": "job"}}
    assert captured["environment"] == {
        "KRAKEN_ASSET_TOKEN": "server-token",
        "KRAKEN_LIVE_MCP_SESSION": "session-1",
    }


def test_partial_import_allows_large_vector_materialization() -> None:
    from types import SimpleNamespace

    captured = {}
    remote = SimpleNamespace(_call=lambda *args, **kwargs: captured.update(kwargs) or {})
    SubmitPluginJobMixin.confirm_partial_plugin_job(
        remote,
        principal=object(),
        job=SimpleNamespace(project_id="project", id="job"),
        idempotency_key="request-1",
    )
    assert captured["timeout"] >= 300
