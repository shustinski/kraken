"""Проверка целостности настроек Hub и реестра плагинов (offscreen, hermetic)."""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QMessageBox

import kraken_core.settings as kraken_settings
import kraken_hub.infrastructure.settings_integrity as integrity_module
from kraken_hub.infrastructure.settings_integrity import (
    BACKUP_KIND_FILE,
    BACKUP_KIND_SNAPSHOT,
    default_plugin_registry_path,
    reset_hub_settings,
    reset_plugin_registry,
    settings_backup_note,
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


class _RegistryBackedSettings:
    """Миниатура QSettings поверх реестра Windows: fileName() — не путь на диске."""

    HIVE = "HKEY_CURRENT_USER\\SOFTWARE\\Kraken\\KrakenHub"

    def __init__(self, values: dict[str, object] | None = None):
        self._values = dict(values or {})

    def fileName(self) -> str:
        return self.HIVE

    def allKeys(self) -> list[str]:
        return sorted(self._values)

    def value(self, key: str, default=None):
        return self._values.get(key, default)

    def setValue(self, key: str, value) -> None:
        self._values[key] = value

    def remove(self, key: str) -> None:
        self._values.pop(key, None)

    def clear(self) -> None:
        self._values.clear()

    def sync(self) -> None:
        return None


def test_validate_hub_settings_accepts_valid_and_empty_values(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "http://127.0.0.1:8080")
    settings.setValue("accounts/catalog", json.dumps([{"account_id": "a1"}], ensure_ascii=False))
    settings.setValue("appearance/theme", "dark")
    settings.setValue("updates/url", "")
    settings.sync()
    assert validate_hub_settings(settings) == ([], [])


def test_validate_hub_settings_reports_bad_server_url(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "127.0.0.1:8080")
    settings.sync()
    problems, keys = validate_hub_settings(settings)
    assert any("server/url" in problem for problem in problems)
    assert keys == ["server/url"]


def test_validate_hub_settings_returns_offending_keys_only(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "http://127.0.0.1:8080")
    settings.setValue("accounts/catalog", "{сломанный json")
    settings.setValue("appearance/theme", "grayscale")
    settings.sync()
    problems, keys = validate_hub_settings(settings)
    assert len(problems) == 2
    assert keys == ["accounts/catalog", "appearance/theme"]


def test_validate_hub_settings_reports_broken_catalog(isolated_settings):
    settings = _settings()
    settings.setValue("accounts/catalog", "{сломанный json")
    settings.sync()
    assert any("accounts/catalog" in problem for problem in validate_hub_settings(settings)[0])
    settings.setValue("accounts/catalog", json.dumps(["не-объект"]))
    settings.sync()
    assert any("accounts/catalog" in problem for problem in validate_hub_settings(settings)[0])


def test_validate_hub_settings_reports_unknown_theme(isolated_settings):
    settings = _settings()
    settings.setValue("appearance/theme", "grayscale")
    settings.sync()
    problems, keys = validate_hub_settings(settings)
    assert any("appearance/theme" in problem for problem in problems)
    assert keys == ["appearance/theme"]
    settings.setValue("appearance/theme", "system")
    settings.sync()
    assert validate_hub_settings(settings) == ([], [])


@pytest.mark.parametrize(
    "value",
    ["dark", "light", "system", "SYSTEM", "Светлая", "Светлый", "Тёмная", "Темная", "Тёмный", "темный"],
)
def test_validate_hub_settings_accepts_theme_synonyms(isolated_settings, value):
    """Приложение понимает эти значения (normalize_theme), значит они не порча."""
    settings = _settings()
    settings.setValue("appearance/theme", value)
    settings.sync()
    assert validate_hub_settings(settings) == ([], [])


@pytest.mark.parametrize("value", ["grayscale", "тёмно-серая", "auto"])
def test_validate_hub_settings_rejects_theme_without_mapping(isolated_settings, value):
    settings = _settings()
    settings.setValue("appearance/theme", value)
    settings.sync()
    assert validate_hub_settings(settings)[1] == ["appearance/theme"]


def test_validate_hub_settings_update_url_allows_local_path(isolated_settings):
    settings = _settings()
    settings.setValue("updates/url", r"C:\kraken\version.json")
    settings.sync()
    assert validate_hub_settings(settings) == ([], [])
    settings.setValue("updates/url", "https://")
    settings.sync()
    assert any("updates/url" in problem for problem in validate_hub_settings(settings)[0])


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


def test_reset_hub_settings_creates_backup_and_removes_offending_key(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "плохой")
    settings.sync()
    backup = reset_hub_settings(settings, ["server/url"])
    assert backup is not None
    assert backup.kind == BACKUP_KIND_FILE
    assert backup.path.name.startswith("KrakenHub.ini.bak-")
    assert backup.path.is_file()
    assert "плохой" in backup.path.read_text(encoding="utf-8")
    assert str(settings.value("server/url", "") or "") == ""


def test_reset_hub_settings_keeps_unrelated_keys(isolated_settings):
    settings = _settings()
    settings.setValue("server/url", "http://127.0.0.1:8080")
    settings.setValue("appearance/theme", "grayscale")
    settings.sync()
    backup = reset_hub_settings(settings, ["appearance/theme"])
    assert backup is not None
    fresh = _settings()
    assert str(fresh.value("server/url", "")) == "http://127.0.0.1:8080"
    assert str(fresh.value("appearance/theme", "") or "") == ""
    assert "http://127.0.0.1:8080" in backup.path.read_text(encoding="utf-8")


def test_reset_hub_settings_without_file_still_removes_keys(isolated_settings):
    # Свежий профиль: файл настроек ещё не создан — сброс допустим без резервной копии.
    assert reset_hub_settings(_settings(), ["server/url"]) is None


def test_reset_hub_settings_without_keys_skips_backup(isolated_settings):
    """Проблема самого файла настроек ключей не даёт: копировать для пустого сброса нечего."""
    settings = _settings()
    settings.setValue("server/url", "http://127.0.0.1:8080")
    settings.sync()
    assert reset_hub_settings(settings, []) is None
    assert str(_settings().value("server/url", "")) == "http://127.0.0.1:8080"
    assert not list((isolated_settings / "settings" / "Kraken").glob("KrakenHub.ini.bak-*"))


def test_reset_hub_settings_snapshots_registry_values(tmp_path, monkeypatch):
    """Боевой вариант: настройки в реестре Windows — копия обязана быть в файле-снимке."""
    monkeypatch.setenv("KRAKEN_DATA_DIR", str(tmp_path / "data"))
    settings = _RegistryBackedSettings(
        {"server/url": "http://127.0.0.1:8080", "appearance/theme": "grayscale"}
    )
    backup = reset_hub_settings(settings, ["appearance/theme"])
    assert backup is not None
    assert backup.kind == BACKUP_KIND_SNAPSHOT
    assert backup.path.parent == default_plugin_registry_path().parent
    assert backup.path.parent.name == "agent"
    assert backup.path.name.startswith("settings-snapshot-")
    payload = json.loads(backup.path.read_text(encoding="utf-8"))
    assert payload["kind"] == "kraken-hub-settings-snapshot"
    assert payload["backend"] == _RegistryBackedSettings.HIVE
    assert payload["values"] == {
        "server/url": "http://127.0.0.1:8080",
        "appearance/theme": "grayscale",
    }
    assert settings.value("appearance/theme", "") == ""
    assert settings.value("server/url") == "http://127.0.0.1:8080"


def test_validate_hub_settings_works_with_registry_backend(tmp_path, monkeypatch):
    """Боевой вариант: fileName() — ключ реестра, а не путь; проверка не падает."""
    monkeypatch.setenv("KRAKEN_DATA_DIR", str(tmp_path / "data"))
    settings = _RegistryBackedSettings({"server/url": "не-адрес", "appearance/theme": "Тёмная"})
    problems, keys = validate_hub_settings(settings)
    assert keys == ["server/url"]
    assert all("Файл настроек" not in problem for problem in problems)


def test_settings_backup_note_matches_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("KRAKEN_DATA_DIR", str(tmp_path / "data"))
    registry_note = settings_backup_note(_RegistryBackedSettings({"server/url": "http://x"}))
    assert "файл-снимок" in registry_note
    assert "рядом с оригиналом" not in registry_note
    assert "сохранять нечего" in settings_backup_note(_RegistryBackedSettings())


def test_settings_backup_note_without_keys_offers_no_backup(tmp_path, monkeypatch):
    monkeypatch.setenv("KRAKEN_DATA_DIR", str(tmp_path / "data"))
    note = settings_backup_note(_RegistryBackedSettings({"server/url": "не-адрес"}), [])
    assert "не потребуется" in note
    assert "рядом с оригиналом" not in note and "файл-снимок" not in note


def test_backup_names_do_not_collide(isolated_settings, monkeypatch):
    monkeypatch.setattr(integrity_module, "_utc_stamp", lambda: "20261216T000000000000Z")
    settings = _settings()
    settings.setValue("appearance/theme", "grayscale")
    settings.sync()
    first = reset_hub_settings(settings, ["appearance/theme"])
    settings.setValue("appearance/theme", "grayscale")
    settings.sync()
    second = reset_hub_settings(settings, ["appearance/theme"])
    assert first is not None and second is not None
    assert first.path != second.path
    assert first.path.is_file() and second.path.is_file()


def test_registry_snapshot_names_do_not_collide(tmp_path, monkeypatch):
    monkeypatch.setenv("KRAKEN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(integrity_module, "_utc_stamp", lambda: "20261216T000000000000Z")
    values = {"appearance/theme": "grayscale"}
    first = reset_hub_settings(_RegistryBackedSettings(dict(values)), ["appearance/theme"])
    second = reset_hub_settings(_RegistryBackedSettings(dict(values)), ["appearance/theme"])
    assert first is not None and second is not None
    assert first.path != second.path
    assert first.path.is_file() and second.path.is_file()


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


class _ChoosingBox(QMessageBox):
    """Заменяет QMessageBox и нажимает кнопку с текстом ``choice``."""

    boxes: list["_ChoosingBox"] = []
    errors: list[str] = []
    choice: str = "Сбросить"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._chosen = None
        _ChoosingBox.boxes.append(self)

    def exec(self):
        for button in self.buttons():
            if button.text() == _ChoosingBox.choice:
                self._chosen = button
        return 0

    def clickedButton(self):
        return self._chosen

    @staticmethod
    def critical(parent, title, text, *args, **kwargs):
        _ChoosingBox.errors.append(text)
        return 0


@pytest.fixture
def choosing_box(monkeypatch):
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    _ChoosingBox.boxes.clear()
    _ChoosingBox.errors.clear()
    _ChoosingBox.choice = "Сбросить"
    monkeypatch.setattr(preferences_module, "QMessageBox", _ChoosingBox)
    yield _ChoosingBox
    _ChoosingBox.boxes.clear()
    _ChoosingBox.errors.clear()


def _broken_registry_file() -> None:
    path = default_plugin_registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{это не json", encoding="utf-8")


def test_check_program_integrity_resets_on_request(qapp, isolated_settings, choosing_box):
    settings = _settings()
    settings.setValue("server/url", "не-адрес")
    settings.sync()
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    assert preferences_module.check_program_integrity() is True
    assert len(choosing_box.boxes) == 1
    shown = choosing_box.boxes[0].text()
    assert "server/url" in shown
    assert shown.startswith("Обнаружены проблемы в настройках:")
    assert "Сбросить" in [button.text() for button in choosing_box.boxes[0].buttons()]
    fresh = _settings()
    assert str(fresh.value("server/url", "") or "") == ""
    backups = list((isolated_settings / "settings" / "Kraken").glob("KrakenHub.ini.bak-*"))
    assert len(backups) == 1


def test_check_program_integrity_header_matches_broken_side(qapp, isolated_settings, choosing_box):
    settings = _settings()
    settings.setValue("server/url", "http://127.0.0.1:8080")
    settings.sync()
    _broken_registry_file()
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    choosing_box.choice = "Оставить"
    assert preferences_module.check_program_integrity() is True
    assert choosing_box.boxes[0].text().startswith("Обнаружены проблемы в реестре плагинов:")

    choosing_box.boxes.clear()
    settings.setValue("server/url", "не-адрес")
    settings.sync()
    assert preferences_module.check_program_integrity() is True
    assert choosing_box.boxes[0].text().startswith("Обнаружены проблемы в настройках и реестре плагинов:")
    # Реестр не тронут: сотрудник нажал «Оставить».
    assert default_plugin_registry_path().exists()


def test_check_program_integrity_keeps_settings_when_declined(qapp, isolated_settings, choosing_box):
    settings = _settings()
    settings.setValue("server/url", "не-адрес")
    settings.sync()
    choosing_box.choice = "Оставить"
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    assert preferences_module.check_program_integrity() is True
    assert str(_settings().value("server/url", "")) == "не-адрес"


def test_check_program_integrity_reports_reset_failure_and_continues(
    qapp, isolated_settings, choosing_box, monkeypatch
):
    """Сбой диска при резервном копировании не роняет запуск: сообщаем и продолжаем."""

    def _fail(*args, **kwargs):
        raise OSError("нет доступа к диску")

    settings = _settings()
    settings.setValue("server/url", "не-адрес")
    settings.sync()
    monkeypatch.setattr(integrity_module.shutil, "copy2", _fail)
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    assert preferences_module.check_program_integrity() is True
    assert choosing_box.errors and "нет доступа к диску" in choosing_box.errors[0]
    assert str(_settings().value("server/url", "")) == "не-адрес"
    assert not list((isolated_settings / "settings" / "Kraken").glob("KrakenHub.ini.bak-*"))


def test_check_program_integrity_reports_partial_reset_failure(
    qapp, isolated_settings, choosing_box, monkeypatch
):
    """Настройки сброшены, реестр плагинов — нет: это отдельное сообщение, а не общий отказ."""

    def _fail(_path):
        raise OSError("реестр не перемещён")

    settings = _settings()
    settings.setValue("server/url", "не-адрес")
    settings.sync()
    _broken_registry_file()
    monkeypatch.setattr(integrity_module, "reset_plugin_registry", _fail)
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    assert preferences_module.check_program_integrity() is True
    assert choosing_box.errors and "реестр не перемещён" in choosing_box.errors[0]
    assert "Настройки сброшены, реестр плагинов — нет" in choosing_box.errors[0]
    # Настройки при этом реально сбросились.
    assert str(_settings().value("server/url", "") or "") == ""


def test_check_program_integrity_quiet_when_valid(qapp, isolated_settings, monkeypatch):
    import kraken_hub.presentation.qt.preferences_dialog as preferences_module

    calls: list = []
    monkeypatch.setattr(preferences_module, "QMessageBox", calls)
    assert preferences_module.check_program_integrity() is False
    assert calls == []
