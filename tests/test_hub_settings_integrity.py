"""Проверка целостности настроек Hub и реестра плагинов (offscreen, hermetic)."""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QMessageBox

import kraken_core.settings as kraken_settings
from kraken_hub.infrastructure.settings_integrity import (
    default_plugin_registry_path,
    reset_hub_settings,
    reset_plugin_registry,
    validate_hub_settings,
    validate_plugin_registry,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """Пустой каталог настроек и каталог данных агента в tmp_path."""
    saved_settings = kraken_settings._directory
    kraken_settings.configure_settings_directory(tmp_path / "settings")
    monkeypatch.setenv("KRAKEN_DATA_DIR", str(tmp_path / "data"))
    try:
        yield tmp_path
    finally:
        kraken_settings._directory = saved_settings


def _settings():
    return kraken_settings.QSettings("Kraken", "KrakenHub")


def test_validate_hub_settings_accepts_valid_and_empty_values(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "http://127.0.0.1:8080")
    settings.setValue("accounts/catalog", json.dumps([{"account_id": "a1"}], ensure_ascii=False))
    settings.setValue("appearance/theme", "dark")
    settings.setValue("updates/url", "")
    settings.sync()
    assert validate_hub_settings(settings) == []


def test_validate_hub_settings_reports_bad_server_url(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "127.0.0.1:8080")
    settings.sync()
    problems = validate_hub_settings(settings)
    assert any("server/url" in problem for problem in problems)


def test_validate_hub_settings_reports_broken_catalog(isolated_settings):
    settings = _settings()
    settings.setValue("accounts/catalog", "{сломанный json")
    settings.sync()
    assert any("accounts/catalog" in problem for problem in validate_hub_settings(settings))
    settings.setValue("accounts/catalog", json.dumps(["не-объект"]))
    settings.sync()
    assert any("accounts/catalog" in problem for problem in validate_hub_settings(settings))


def test_validate_hub_settings_reports_unknown_theme(isolated_settings):
    settings = _settings()
    settings.setValue("appearance/theme", "grayscale")
    settings.sync()
    problems = validate_hub_settings(settings)
    assert any("appearance/theme" in problem for problem in problems)
    settings.setValue("appearance/theme", "system")
    settings.sync()
    assert validate_hub_settings(settings) == []


def test_validate_hub_settings_update_url_allows_local_path(isolated_settings):
    settings = _settings()
    settings.setValue("updates/url", r"C:\kraken\version.json")
    settings.sync()
    assert validate_hub_settings(settings) == []
    settings.setValue("updates/url", "https://")
    settings.sync()
    assert any("updates/url" in problem for problem in validate_hub_settings(settings))


def test_validate_plugin_registry_missing_file_is_ok(tmp_path):
    assert validate_plugin_registry(tmp_path / "plugin-registry.json") == []


def test_validate_plugin_registry_accepts_generated_shape(tmp_path):
    path = tmp_path / "plugin-registry.json"
    path.write_text(
        json.dumps({"plugins": [{"operation": "layer.stitch.v1", "command": ["python", "-m", "w"]}]})
    )
    assert validate_plugin_registry(path) == []


def test_validate_plugin_registry_reports_broken_json(tmp_path):
    path = tmp_path / "plugin-registry.json"
    path.write_text("{это не json")
    problems = validate_plugin_registry(path)
    assert len(problems) == 1
    assert "plugin-registry.json" in problems[0]


def test_validate_plugin_registry_reports_missing_fields_and_duplicates(tmp_path):
    path = tmp_path / "plugin-registry.json"
    path.write_text(
        json.dumps(
            {
                "plugins": [
                    {"operation": "a.v1", "command": ["x"]},
                    {"operation": "a.v1", "command": ["y"]},
                    {"command": ["z"]},
                    {"operation": "b.v1", "command": []},
                ]
            }
        )
    )
    problems = validate_plugin_registry(path)
    assert any("a.v1" in problem and "несколько раз" in problem for problem in problems)
    assert any("№3" in problem and "operation" in problem for problem in problems)
    assert any("b.v1" in problem and "command" in problem for problem in problems)


def test_reset_hub_settings_creates_backup_and_clears(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "плохой")
    settings.sync()
    backup = reset_hub_settings(settings)
    assert backup is not None
    assert backup.name.startswith("KrakenHub.ini.bak-")
    assert backup.is_file()
    assert "плохой" in backup.read_text(encoding="utf-8")
    assert str(settings.value("server/url", "") or "") == ""


def test_reset_hub_settings_without_file_still_clears(isolated_settings):
    # Свежий профиль: файл настроек ещё не создан — сброс допустим без резервной копии.
    assert reset_hub_settings(_settings()) is None


def test_reset_plugin_registry_moves_file_to_backup(tmp_path):
    path = tmp_path / "agent" / "plugin-registry.json"
    path.parent.mkdir(parents=True)
    path.write_text("{сломанный", encoding="utf-8")
    backup = reset_plugin_registry(path)
    assert backup is not None
    assert not path.exists()
    assert backup.name.startswith("plugin-registry.json.bak-")
    assert backup.read_text(encoding="utf-8") == "{сломанный"
    assert reset_plugin_registry(path) is None


def test_default_plugin_registry_path_uses_kraken_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("KRAKEN_DATA_DIR", str(tmp_path))
    assert default_plugin_registry_path() == tmp_path.resolve() / "agent" / "plugin-registry.json"


class _ResetChoosingBox(QMessageBox):
    """Заменяет QMessageBox и нажимает «Сбросить»."""

    boxes: list["_ResetChoosingBox"] = []

    def __init__(self, parent=None):
        super().__init__(parent)
        self._chosen = None
        _ResetChoosingBox.boxes.append(self)

    def exec(self):
        for button in self.buttons():
            if button.text() == "Сбросить":
                self._chosen = button
        return 0

    def clickedButton(self):
        return self._chosen


def test_check_program_integrity_resets_on_request(qapp, isolated_settings, monkeypatch):
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    settings = _settings()
    settings.setValue("server/url", "не-адрес")
    settings.sync()
    monkeypatch.setattr(preferences_module, "QMessageBox", _ResetChoosingBox)
    _ResetChoosingBox.boxes.clear()
    assert preferences_module.check_program_integrity() is True
    assert len(_ResetChoosingBox.boxes) == 1
    shown = _ResetChoosingBox.boxes[0].text()
    assert "server/url" in shown
    assert "Сбросить" in [button.text() for button in _ResetChoosingBox.boxes[0].buttons()]
    fresh = _settings()
    assert str(fresh.value("server/url", "") or "") == ""
    backups = list((isolated_settings / "settings" / "Kraken").glob("KrakenHub.ini.bak-*"))
    assert len(backups) == 1


def test_check_program_integrity_keeps_settings_when_declined(qapp, isolated_settings, monkeypatch):
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    class _DeclineBox(_ResetChoosingBox):
        def exec(self):
            for button in self.buttons():
                if button.text() == "Оставить":
                    self._chosen = button
            return 0

    settings = _settings()
    settings.setValue("server/url", "не-адрес")
    settings.sync()
    monkeypatch.setattr(preferences_module, "QMessageBox", _DeclineBox)
    assert preferences_module.check_program_integrity() is True
    assert str(_settings().value("server/url", "")) == "не-адрес"


def test_check_program_integrity_quiet_when_valid(qapp, isolated_settings, monkeypatch):
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    calls: list = []
    monkeypatch.setattr(preferences_module, "QMessageBox", calls)
    assert preferences_module.check_program_integrity() is False
    assert calls == []
