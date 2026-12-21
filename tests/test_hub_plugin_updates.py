import hashlib
import json
from pathlib import Path

from kraken_core.plugins import PluginInventoryItem, PluginMetadata
from kraken_core.runtime import current_platform
from kraken_hub.infrastructure import plugin_updates
from kraken_hub.presentation.qt.parts.deletion_reason_dialog import _plugin_panel


def test_frozen_hub_offers_install_and_update_from_published_catalog(qtbot, monkeypatch, tmp_path):
    import sys

    from kraken_admin.infrastructure.update_publication import publish_update
    from kraken_core.plugins import PluginExecutable, load_plugin_catalog
    from kraken_hub.composition.app import bundled_catalog_path

    root = tmp_path / "api/v1/updates"
    installer = tmp_path / "setup.exe"
    installer.write_bytes(b"test fixture")
    for product, version in (("contour", "0.11.0"), ("neuralimage", "6.4.0")):
        publish_update(root, product, "stable", version, installer, "Обновление")
    apps = load_plugin_catalog(bundled_catalog_path())
    existing = tmp_path / "Contour-0.10.1.exe"
    existing.touch()
    registration = PluginMetadata(
        "contour", "Contour", version="0.10.1", executables={"windows": PluginExecutable(path=str(existing))}
    )
    registrations = [registration]
    monkeypatch.setattr(plugin_updates, "scan_windows_plugin_registry", lambda: registrations)
    monkeypatch.setattr(plugin_updates, "scan_plugin_directory", lambda _: [])
    monkeypatch.setattr(plugin_updates, "source_plugins_only", lambda: False)
    monkeypatch.setattr(plugin_updates, "current_platform", lambda: "windows")
    monkeypatch.setattr("kraken_core.updater.current_platform", lambda: "windows")
    monkeypatch.setattr("kraken_core.plugins.current_platform", lambda: "windows")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(plugin_updates.metadata, "version", lambda _: "6.4.0")
    panel = _plugin_panel([PluginInventoryItem(app) for app in apps], server_url=lambda: tmp_path.as_posix())
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitUntil(lambda: all(row.state is not None for row in panel.rows.values()) and not panel.tasks.busy)
    for key, action in (("neuralimage", "Установить"), ("contour", "Обновить")):
        row = panel.rows[key]
        assert row.selected.isEnabled(), row.versions.text()
        assert row.action_button.text() == action
        assert row.action_button.isEnabled()
        row.selected.click()
        assert panel.install_button.isEnabled()
    assert not panel.rows["krona"].selected.isEnabled()

    def install(path):
        assert path.read_bytes() == installer.read_bytes()
        installed = tmp_path / "NeuralImage-6.4.0.exe"
        installed.touch()
        registrations.append(
            PluginMetadata(
                "neuralimage", "NeuralImage", version="6.4.0",
                executables={"windows": PluginExecutable(path=str(installed))},
            )
        )

    monkeypatch.setattr(plugin_updates, "run_installer", install)
    panel.rows["neuralimage"].action_button.click()
    qtbot.waitUntil(lambda: not panel.tasks.busy)
    assert panel.rows["neuralimage"].state.local.version == "6.4.0"
    assert not panel.rows["neuralimage"].action_button.isEnabled()
    assert panel.rows["contour"].selected.isChecked()


def test_local_plugin_reports_source_when_source_plugins_only(tmp_path, monkeypatch):
    registered = tmp_path / "registered"
    contour = registered / "contour"
    contour.mkdir(parents=True)
    executable = contour / "Contour.exe"
    executable.touch()
    (contour / "plugin.json").write_text(
        json.dumps(
            {
                "id": "contour",
                "version": "1.0",
                "executables": {current_platform(): {"path": str(executable)}},
            }
        )
    )
    source = tmp_path / "source-plugins" / "contour"
    source.mkdir(parents=True)
    (source / "plugin.json").write_text(json.dumps({"id": "contour", "version": "2.0"}))
    monkeypatch.setenv("KRAKEN_REGISTERED_PLUGINS_DIR", str(registered))
    monkeypatch.setenv("KRAKEN_SOURCE_PLUGINS_ONLY", "1")

    local = plugin_updates.local_plugin(PluginMetadata("contour", "Contour", source_dir=str(source)))

    assert (local.installed, local.from_source, local.version) == (True, True, "2.0")


def test_selective_contour_update(qtbot, monkeypatch, tmp_path):
    registered = tmp_path / "registered"
    contour = registered / "contour"
    contour.mkdir(parents=True)
    executable = contour / "Contour.exe"
    executable.touch()

    def register(version):
        (contour / "plugin.json").write_text(
            json.dumps(
                {
                    "id": "contour",
                    "version": version,
                    "executables": {current_platform(): {"path": str(executable)}},
                }
            )
        )

    register("1.0")
    monkeypatch.setenv("KRAKEN_REGISTERED_PLUGINS_DIR", str(registered))
    payload = b"test installer"
    (tmp_path / "setup.exe").write_bytes(payload)
    manifest = tmp_path / "version.json"
    manifest.write_text(
        json.dumps(
            {
                "version": "2.0",
                "download_url": "setup.exe",
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    )
    contour_item = PluginInventoryItem(
        PluginMetadata(
            "contour",
            "Contour",
            version="8.0",
            update_manifests={current_platform(): str(manifest)},
        )
    )
    other = PluginInventoryItem(PluginMetadata("additional", "Additional", version="9.0"))
    panel = _plugin_panel([contour_item, other])
    qtbot.addWidget(panel)
    calls = []

    def run(path: Path):
        assert path.read_bytes() == payload
        calls.append(path.name)
        register("2.0")

    monkeypatch.setattr(plugin_updates, "run_installer", run)
    panel.show()
    row = panel.rows["contour"]
    qtbot.waitUntil(lambda: panel.check_button.isEnabled() and row.selected.isEnabled())
    assert "Установлено: 1.0" in row.versions.text()
    assert "Доступно: 2.0" in row.versions.text()
    assert "Источник не настроен" in panel.rows["additional"].versions.text()
    row.selected.setChecked(True)
    panel.install_button.click()
    qtbot.waitUntil(lambda: "Обновлено" in row.versions.text())
    assert calls == ["setup.exe"]
    assert "Установлено: 2.0" in row.versions.text()
    assert not row.selected.isEnabled()


def test_bad_digest_and_unconfirmed_version(tmp_path, monkeypatch):
    import pytest
    from kraken_core.updater import ReleaseInfo

    data = b"installer"
    package = tmp_path / "setup.exe"
    package.write_bytes(data)
    local = plugin_updates.LocalPlugin(PluginMetadata("contour", "Contour"), True, "1")
    monkeypatch.setattr(plugin_updates, "local_plugin", lambda plugin: local)
    calls = []
    monkeypatch.setattr(plugin_updates, "run_installer", calls.append)
    for digest, error in [("a" * 64, "SHA-256"), (hashlib.sha256(data).hexdigest(), "ожидалась версия")]:
        release = ReleaseInfo("2", str(package), sha256=digest)
        state = plugin_updates.PluginRelease(local, "", release, "")
        with pytest.raises(ValueError, match=error):
            plugin_updates.install_release(state)
    assert len(calls) == 1


def test_batch_continues_after_one_installer_fails(qtbot, monkeypatch, tmp_path):
    from kraken_core.updater import ReleaseInfo
    from kraken_hub.presentation.qt import plugin_updates as panel_module

    ids = ("contour", "krona", "karakal")
    items = [PluginInventoryItem(PluginMetadata(key, key)) for key in ids]
    calls = []

    def check(plugin, server):
        local = plugin_updates.LocalPlugin(plugin, True, "1")
        return plugin_updates.PluginRelease(local, server, ReleaseInfo("2"), "Есть обновление")

    def install(state):
        plugin = state.local.plugin
        calls.append(plugin.id)
        if plugin.id == "contour":
            raise OSError("Установщик занят")
        return plugin_updates.LocalPlugin(plugin, True, "2")

    monkeypatch.setattr(panel_module, "check_release", check)
    monkeypatch.setattr(panel_module, "install_release", install)
    panel = _plugin_panel(items)
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitUntil(lambda: all(row.selected.isEnabled() for row in panel.rows.values()))
    for key in ids[:2]:
        panel.rows[key].selected.setChecked(True)
    panel.install_button.click()
    qtbot.waitUntil(lambda: "Обновлено" in panel.rows["krona"].versions.text())
    assert calls == ["contour", "krona"]
    assert "Установщик занят" in panel.rows["contour"].versions.text()
    assert panel.rows["karakal"].state.local.version == "1"
