"""Проверка целостности настроек Hub и реестра плагинов агента.

Модуль не использует Qt: валидаторы и сброс работают с ``QSettings``-подобным
объектом (нужны ``fileName``, ``allKeys``, ``value``, ``remove`` и ``sync``) и
путями на диске, поэтому их легко тестировать и вызывать из любых слоёв.

На боевой машине настройки лежат в реестре Windows (``fileName()`` возвращает
ключ вида ``HKEY_CURRENT_USER\\SOFTWARE\\Kraken\\KrakenHub``, а файл INI
появляется только после ``configure_settings_directory``), поэтому резервное
сохранение делает снимок значений в JSON-файл, а не копирует файл настроек.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse

from kraken_core.theme import THEME_DARK, THEME_LIGHT, THEME_SYSTEM

SERVER_URL_KEY = "server/url"
ACCOUNTS_KEY = "accounts/catalog"
THEME_KEY = "appearance/theme"
UPDATE_URL_KEY = "updates/url"

# Наборы значений темы, которые приложение понимает явно. normalize_theme
# (kraken_core.theme) распознаёт «system», англоязычные и русские названия
# светлой темы, а всё остальное молча считает тёмной. Русские названия тёмной
# темы сюда добавлены, чтобы не отбраковать корректные исторические значения;
# значения без понятного соответствия (например, «grayscale») считаются порчей.
_LIGHT_THEME_VALUES = frozenset({THEME_LIGHT, "светлая", "светлый"})
_DARK_THEME_VALUES = frozenset({THEME_DARK, "тёмная", "темная", "тёмный", "темный"})
_SYSTEM_THEME_VALUES = frozenset({THEME_SYSTEM})
_KNOWN_THEME_VALUES = _LIGHT_THEME_VALUES | _DARK_THEME_VALUES | _SYSTEM_THEME_VALUES

BACKUP_KIND_FILE = "file"
BACKUP_KIND_SNAPSHOT = "snapshot"


class SettingsBackup(NamedTuple):
    """Что сохранено при сбросе: путь копии и её род.

    ``kind`` равен ``"file"`` для копии файла настроек и ``"snapshot"`` для
    JSON-снимка значений (боевой вариант: настройки в реестре Windows).
    """

    path: Path
    kind: str


def default_plugin_registry_path() -> Path:
    """Путь к реестру плагинов, который пишет AgentRuntime при старте агента.

    Совпадает с разрешением ``data_dir`` в composition-корне:
    ``KRAKEN_DATA_DIR`` или ``~/.kraken``, подкаталог ``agent``.
    """
    override = os.environ.get("KRAKEN_DATA_DIR")
    root = Path(override).expanduser().resolve() if override else (Path.home() / ".kraken").resolve()
    return root / "agent" / "plugin-registry.json"


def _text(settings, key: str) -> str:
    raw = settings.value(key, "")
    return str(raw or "").strip()


def _http_url_problem(value: str) -> bool:
    """True, если значение похоже на испорченный адрес http(s)."""
    parsed = urlparse(value)
    return parsed.scheme not in {"http", "https"} or not parsed.netloc


def _theme_is_known(value: str) -> bool:
    return value.strip().lower() in _KNOWN_THEME_VALUES


def _registry_file_problem(path: Path, reason: str) -> str:
    return f"Файл реестра плагинов «{path}» повреждён: {reason}."


def validate_hub_settings(settings) -> tuple[list[str], list[str]]:
    """Возвращает ``(описания проблем, ключи настроек для сброса)``.

    Пустой список проблем означает, что настройки целы. В ключи попадают только
    повреждённые параметры — при сбросе удаляются именно они, остальные значения
    остаются. Проблема самого файла настроек (файл есть, но не читается) ключа
    не имеет: её сброс параметров не чинит, поэтому она только сообщается.
    """
    problems: list[str] = []
    keys: list[str] = []
    file_name = str(settings.fileName() or "")
    if file_name:
        path = Path(file_name)
        if path.exists():
            try:
                with path.open("rb"):
                    pass
            except OSError as exc:
                reason = exc.strerror or str(exc)
                problems.append(f"Файл настроек «{path}» существует, но не читается: {reason}.")
    server_url = _text(settings, SERVER_URL_KEY)
    if server_url and _http_url_problem(server_url):
        problems.append("Параметр «server/url» должен быть адресом http:// или https:// с именем сервера.")
        keys.append(SERVER_URL_KEY)
    raw_catalog = settings.value(ACCOUNTS_KEY, "")
    catalog_text = raw_catalog if isinstance(raw_catalog, str) else ""
    if catalog_text.strip():
        catalog_problem = "Параметр «accounts/catalog» должен содержать JSON-список учётных записей."
        try:
            catalog = json.loads(catalog_text)
        except ValueError:
            problems.append(catalog_problem)
            keys.append(ACCOUNTS_KEY)
        else:
            if not isinstance(catalog, list) or any(not isinstance(item, dict) for item in catalog):
                problems.append(catalog_problem)
                keys.append(ACCOUNTS_KEY)
    theme = _text(settings, THEME_KEY)
    if theme and not _theme_is_known(theme):
        problems.append(f"Параметр «appearance/theme» содержит неизвестное значение «{theme}».")
        keys.append(THEME_KEY)
    update_url = _text(settings, UPDATE_URL_KEY)
    if update_url and "://" in update_url and _http_url_problem(update_url):
        problems.append("Параметр «updates/url» должен быть адресом http:// или https:// либо локальным путём.")
        keys.append(UPDATE_URL_KEY)
    return problems, keys


def validate_plugin_registry(path: Path) -> list[str]:
    """Проверяет JSON-реестр плагинов агента; отсутствующий файл — не проблема."""
    file = Path(path)
    if not file.exists():
        return []
    try:
        payload = json.loads(file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return [_registry_file_problem(file, f"не удаётся прочитать JSON ({exc})")]
    if not isinstance(payload, dict) or not isinstance(payload.get("plugins"), list):
        return [_registry_file_problem(file, "ожидался объект со списком «plugins»")]
    problems: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(payload["plugins"], start=1):
        if not isinstance(entry, dict):
            problems.append(_registry_file_problem(file, f"запись №{index} не является объектом"))
            continue
        operation = entry.get("operation")
        if not isinstance(operation, str) or not operation.strip():
            problems.append(_registry_file_problem(file, f"у записи №{index} отсутствует имя операции (operation)"))
            continue
        command = entry.get("command")
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(part, str) or not part for part in command)
        ):
            problems.append(_registry_file_problem(file, f"у операции «{operation}» отсутствует команда запуска (command)"))
        if operation in seen:
            problems.append(_registry_file_problem(file, f"операция «{operation}» встречается несколько раз"))
        seen.add(operation)
    return problems


def _utc_stamp() -> str:
    """Метка времени резервной копии с микросекундами, чтобы имена не совпадали."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def _unique_path(path: Path) -> Path:
    """Первый свободный путь: если такой уже есть, добавляет «-1», «-2», ..."""
    candidate = path
    index = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}-{index}")
        index += 1
    return candidate


def _settings_values(settings) -> dict[str, object]:
    return {str(key): settings.value(str(key), "") for key in settings.allKeys()}


def _snapshot_directory() -> Path:
    """Каталог данных агента: сюда кладутся снимки значений настроек."""
    return default_plugin_registry_path().parent


def settings_backup_note(settings, keys: Sequence[str] | None = None) -> str:
    """Как сброс сохранит текущие значения — для текста подтверждения.

    Формулировка зависит от того, где реально лежат настройки: файл INI или
    реестр Windows, иначе диалог обещал бы резервную копию, которой не будет.
    Когда вызывающий явно передал пустой список ключей (например, проблема
    самого файла настроек), удалять нечего и резервная копия не создаётся.
    """
    if keys is not None and not keys:
        return "Сброс не удалит ни одного параметра, поэтому резервная копия не потребуется."
    file_name = str(settings.fileName() or "")
    if file_name and Path(file_name).is_file():
        return "Файл настроек сохранится в резервную копию рядом с оригиналом."
    if _settings_values(settings):
        return (
            "Значения настроек лежат не в файле (обычно это реестр Windows), поэтому они "
            f"будут сохранены в файл-снимок в каталоге «{_snapshot_directory()}»."
        )
    return "Сейчас сохранять нечего: повреждённых значений ещё нет на диске."


def _backup_settings(settings) -> SettingsBackup | None:
    """Резервирует текущие значения настроек; возвращает None, если резервировать нечего."""
    file_name = str(settings.fileName() or "")
    if file_name:
        source = Path(file_name)
        if source.is_file():
            target = _unique_path(source.with_name(f"{source.name}.bak-{_utc_stamp()}"))
            shutil.copy2(source, target)
            return SettingsBackup(target, BACKUP_KIND_FILE)
    values = _settings_values(settings)
    if not values:
        return None
    directory = _snapshot_directory()
    directory.mkdir(parents=True, exist_ok=True)
    target = _unique_path(directory / f"settings-snapshot-{_utc_stamp()}.json")
    payload = {
        "kind": "kraken-hub-settings-snapshot",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": file_name,
        "values": values,
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return SettingsBackup(target, BACKUP_KIND_SNAPSHOT)


def reset_hub_settings(settings, keys: Sequence[str]) -> SettingsBackup | None:
    """Сохраняет текущие значения и удаляет только повреждённые параметры.

    Возвращает описание резервной копии (путь и род) либо None, если
    резервировать было нечего — например, в свежем профиле или когда сбросу не
    передали ни одного ключа: пустому сбросу нечего защищать копией.
    Остальные параметры остаются нетронутыми. Ошибки диска не глотаются: о них
    сообщает вызывающий код.
    """
    settings.sync()
    unique_keys = list(dict.fromkeys(str(key) for key in keys))
    backup = _backup_settings(settings) if unique_keys else None
    for key in unique_keys:
        settings.remove(key)
    settings.sync()
    return backup


def reset_plugin_registry(path: Path) -> Path | None:
    """Переносит файл реестра плагинов в резервную копию; Hub создаст новый при старте агента."""
    file = Path(path)
    if not file.exists():
        return None
    backup = _unique_path(file.with_name(f"{file.name}.bak-{_utc_stamp()}"))
    shutil.move(str(file), str(backup))
    return backup
