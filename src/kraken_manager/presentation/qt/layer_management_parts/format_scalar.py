"""layer_management: format scalar."""
from __future__ import annotations
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from kraken_manager.presentation.qt.layer_management_parts.module_state import (
    _EVENT_TYPE_LABELS,
    _FIELD_LABELS,
    _ID_FIELD_SUFFIXES,
    _ROLE_LABELS,
    _STATE_LABELS,
)

@dataclass(frozen=True, slots=True)
class PipelineNode:
    node_id: str
    title: str
    kind: str
    subtitle: str = ""
    representation_id: str = ""
    active: bool = False
    state: str = ""
    details: dict[str, object] = field(default_factory=dict)
    property_events: tuple[object, ...] | None = field(default=None, compare=False, repr=False)
    grouped_nodes: tuple[PipelineNode, ...] = field(default=(), compare=False, repr=False)

@dataclass(frozen=True, slots=True)
class PipelineLane:
    lane_id: str
    title: str
    nodes: tuple[PipelineNode, ...]
    edges: tuple[tuple[str, str], ...]

@dataclass(frozen=True, slots=True)
class LayerPipelineSnapshot:
    project_id: str
    layer_id: str
    lanes: tuple[PipelineLane, ...] = ()

@dataclass(frozen=True, slots=True)
class ObjectHistoryEntry:
    recorded_at: str
    actor: str
    event_type: str
    payload: object = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class ObjectPropertiesSnapshot:
    title: str
    object_kind: str
    properties: tuple[tuple[str, object], ...]
    history: tuple[ObjectHistoryEntry, ...] = ()
    notes: tuple[Mapping[str, object], ...] = ()
    files: tuple[Mapping[str, object], ...] = ()
    versions: tuple[Mapping[str, object], ...] = ()
    actions: tuple[tuple[str, Callable[[], None]], ...] = field(
        default=(),
        compare=False,
        repr=False,
    )
    file_actions: tuple[
        tuple[str, Callable[[Mapping[str, object]], None]], ...
    ] = field(default=(), compare=False, repr=False)
    version_actions: tuple[
        tuple[str, Callable[[Mapping[str, object]], None]], ...
    ] = field(default=(), compare=False, repr=False)
    temporal_loader: (
        Callable[
            [ObjectHistoryEntry],
            ObjectPropertiesSnapshot | None,
        ]
        | None
    ) = field(default=None, compare=False, repr=False)
    history_loader: Callable[[], tuple[ObjectHistoryEntry, ...]] | None = field(
        default=None,
        compare=False,
        repr=False,
    )

    notes_loader: Callable[[], tuple[Mapping[str, object], ...]] | None = field(default=None, compare=False, repr=False)
    files_loader: Callable[[], tuple[Mapping[str, object], ...]] | None = field(default=None, compare=False, repr=False)
    versions_loader: Callable[[], tuple[Mapping[str, object], ...]] | None = field(
        default=None, compare=False, repr=False
    )


def _without_identifiers(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            key: _without_identifiers(item) for key, item in value.items()
            if str(key) != "id" and not str(key).endswith(("_id", "_ids"))
            and not any(part in str(key).casefold() for part in ("sha256", "fingerprint", "token"))
            and not _is_uuid_like(item)
        }
    if isinstance(value, (list, tuple, set)):
        return [_without_identifiers(item) for item in value if not _is_uuid_like(item)]
    return None if _is_uuid_like(value) else value


def _display_value(value: object) -> str:
    value = _without_identifiers(value)
    if value is None or value == "":
        return "—"
    if isinstance(value, (Mapping, list, tuple, set)):
        serializable = dict(value) if isinstance(value, Mapping) else value
        return json.dumps(
            list(value) if isinstance(value, set) else serializable,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    if isinstance(value, bool):
        return "Да" if value else "Нет"
    return str(value)

def _local_timestamp(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return str(value) or "—"
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone()
    return parsed.strftime("%d.%m.%Y %H:%M:%S")


def format_creation_date(value: object) -> str:
    """Date part (``D.M.YYYY``) of a creation stamp, or ``""`` when unusable.

    Reuses the project's ISO-timestamp convention (see :func:`_local_timestamp`),
    so the pipeline footer and the properties dialog format dates identically.
    """
    if isinstance(value, datetime):
        parsed = value
    else:
        if value is None or value == "":
            return ""
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return ""
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone()
    return parsed.strftime("%d.%m.%Y")


_PROPERTY_STATES = {
    "waiting_for_user": "Ожидает действий пользователя",
    "queued": "В очереди", "running": "Выполняется", "succeeded": "Завершено",
    "failed": "Ошибка", "cancelled": "Отменено", "active": "Активен",
    "archived": "Архивирован", "draft": "Подготовка", "staging": "Подготовка файлов",
    "launched": "Запущено", "partial": "Частичный результат",
    "importing": "Сохранение результата", "recovery_required": "Требуется восстановление",
    "awaiting_authorization": "Ожидает разрешения",
    "empty": "Пусто", "image_ready": "Изображение", "processing": "Обработка",
    "vectorized": "Векторизовано", "in_review": "На проверке",
    "returned_unchanged": "Возврат без изменений",
    "returned_changed": "Возврат с изменениями",
    "approved": "Принято", "changes_requested": "Нужны исправления",
    "conflict": "Конфликт", "error": "Ошибка",
    "not_checked": "Не проверено", "checked": "Проверено",
}
_PROPERTY_TYPES = {
    "metal": "Металл", "contact": "Контакты", "gate": "Затворы", "diffusion": "Диффузия",
    "image": "Изображения", "vector": "Векторы", "binary": "Бинарные изображения",
    "source": "Исходные изображения", "confidence": "Уверенность модели",
    "y_down": "Y вниз", "y_up": "Y вверх", "result": "Результат",
    "model": "Модель", "dataset": "Выборка",
}
_PROPERTY_DATES = {"Когда добавлен", "Создан", "Изменён", "Дата объекта", "Дата запуска"}


def _property_display_value(name: str, value: object) -> str:
    if name in _PROPERTY_DATES:
        return _local_timestamp(str(value))
    if name in {"Состояние", "Состояние объекта", "Состояние запуска", "Статус", "Проверка"}:
        return _PROPERTY_STATES.get(str(value), _display_value(value))
    if name in {"Тип слоя", "Тип результата", "Вид представления", "Назначение", "Ориентация"}:
        return _PROPERTY_TYPES.get(str(value), _display_value(value))
    if name == "Плагин":
        return {"contour": "Contour", "neuralimage": "NeuralImage", "karakal": "Karakal"}.get(str(value).casefold(), _display_value(value))
    if name == "Режим хранения":
        return {"managed_copy": "Файлы в проекте", "external": "Внешние файлы"}.get(str(value), _display_value(value))
    if name == "Размер":
        return _format_bytes(value) or _display_value(value)
    if name == "Прогресс":
        try:
            progress = float(value)
        except (TypeError, ValueError):
            return _display_value(value)
        return f"{progress * 100:.0f}%" if 0 <= progress <= 1 else _display_value(value)
    return _display_value(value)

def _event_type_label(event_type: str) -> str:
    label = _EVENT_TYPE_LABELS.get(event_type)
    if label:
        return label
    spaced = "".join(f" {char}" if char.isupper() else char for char in event_type).strip()
    return spaced or event_type or "—"

def _is_uuid_like(value: object) -> bool:
    text = str(value or "").strip()
    if len(text) != 36:
        return False
    parts = text.split("-")
    return len(parts) == 5 and all(
        part and all(character in "0123456789abcdefABCDEF" for character in part)
        for part in parts
    )

def _format_bytes(value: object) -> str | None:
    try:
        size = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if size < 0:
        return None
    units = ("Б", "КБ", "МБ", "ГБ", "ТБ")
    amount = float(size)
    unit = units[0]
    for candidate in units:
        unit = candidate
        if amount < 1024 or candidate == units[-1]:
            break
        amount /= 1024
    if unit == "Б":
        return f"{size} {unit}"
    return f"{amount:.1f} {unit}"

def _format_scalar(key: str, value: object) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "Да" if value else "Нет"
    if key.endswith("_at") or key in {"due_at", "created_at", "updated_at", "finished_at", "recorded_at"}:
        return _local_timestamp(str(value))
    if key in {"size_bytes", "total_size_bytes"}:
        formatted = _format_bytes(value)
        if formatted is not None:
            return formatted
    if key == "progress":
        try:
            return f"{float(value) * 100:.0f}%"
        except (TypeError, ValueError):
            pass
    if key == "role":
        return _ROLE_LABELS.get(str(value), str(value))
    if key == "state" or key.endswith("_state"):
        return _STATE_LABELS.get(str(value), str(value))
    if key in {"width", "height", "order", "revision", "batch_revision", "file_count", "publication_sequence"}:
        return str(value)
    if key == "sha256":
        text = str(value)
        return text if len(text) <= 16 else f"{text[:12]}…"
    return str(value)

def _field_label(key: str) -> str:
    return _FIELD_LABELS.get(key, key.replace("_", " "))

def _should_skip_key(key: str) -> bool:
    if key in _ID_FIELD_SUFFIXES:
        return True
    if key.endswith("_id") or key.endswith("_ids"):
        return True
    if key.endswith("_fingerprint"):
        return True
    return key in {
        "blob",
        "external",
        "comparisons",
        "frame_confidence",
        "report",
        "parameters",
        "manifest",
        "result",
        "items",
        "selection",
        "deactivated",
    }

def _append_lines(lines: list[str], key: str, value: object) -> None:
    if isinstance(value, (Mapping, list, tuple, set)):
        return
    text = _format_scalar(key, value)
    if text and text != "—":
        lines.append(f"{_field_label(key)}: {text}")

def _append_mapping_fields(lines: list[str], payload: Mapping[str, object], keys: tuple[str, ...]) -> None:
    for key in keys:
        if key not in payload:
            continue
        value = payload.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, Mapping):
            continue
        if _is_uuid_like(value):
            continue
        _append_lines(lines, key, value)
