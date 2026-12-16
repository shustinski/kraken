"""Проверка целостности настроек Hub и реестра плагинов агента.

Модуль не использует Qt: валидаторы работают с ``QSettings``-подобным
объектом (достаточно метода ``value``) и путями на диске, поэтому их легко
тестировать и вызывать из любых слоёв.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from kraken_core.theme import THEME_DARK, THEME_LIGHT, THEME_SYSTEM, normalize_theme

SERVER_URL_KEY = "server/url"
ACCOUNTS_KEY = "accounts/catalog"
THEME_KEY = "appearance/theme"
UPDATE_URL_KEY = "updates/url"

_KNOWN_THEMES = frozenset({THEME_DARK, THEME_LIGHT, THEME_SYSTEM})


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
    if value.lower() in _KNOWN_THEMES:
        return True
    # normalize_theme понимает исторические локализованные значения
    # («Светлая» и т. п.); неизвестное же значение он молча превращает в dark.
    return normalize_theme(value) != THEME_DARK


def _registry_file_problem(path: Path, reason: str) -> str:
    return f"Файл реестра плагинов «{path}» повреждён: {reason}."


def validate_hub_settings(settings) -> list[str]:
    """Возвращает список человекочитаемых проблем в настройках Hub (пусто — всё в порядке)."""
    problems: list[str] = []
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
    raw_catalog = settings.value(ACCOUNTS_KEY, "")
    catalog_text = raw_catalog if isinstance(raw_catalog, str) else ""
    if catalog_text.strip():
        catalog_problem = "Параметр «accounts/catalog» должен содержать JSON-список учётных записей."
        try:
            catalog = json.loads(catalog_text)
        except ValueError:
            problems.append(catalog_problem)
        else:
            if not isinstance(catalog, list) or any(not isinstance(item, dict) for item in catalog):
                problems.append(catalog_problem)
    theme = _text(settings, THEME_KEY)
    if theme and not _theme_is_known(theme):
        problems.append(f"Параметр «appearance/theme» содержит неизвестное значение «{theme}».")
    update_url = _text(settings, UPDATE_URL_KEY)
    if update_url and "://" in update_url and _http_url_problem(update_url):
        problems.append("Параметр «updates/url» должен быть адресом http:// или https:// либо локальным путём.")
    return problems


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


def _backup_path(path: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return path.with_name(f"{path.name}.bak-{stamp}")


def reset_hub_settings(settings) -> Path | None:
    """Копирует INI настроек в резервную копию и очищает их; возвращает путь копии."""
    backup: Path | None = None
    file_name = str(settings.fileName() or "")
    if file_name:
        source = Path(file_name)
        if source.exists():
            backup = _backup_path(source)
            shutil.copy2(source, backup)
    settings.clear()
    settings.sync()
    return backup


def reset_plugin_registry(path: Path) -> Path | None:
    """Переносит файл реестра плагинов в резервную копию; Hub создаст новый при старте агента."""
    file = Path(path)
    if not file.exists():
        return None
    backup = _backup_path(file)
    shutil.move(str(file), str(backup))
    return backup
