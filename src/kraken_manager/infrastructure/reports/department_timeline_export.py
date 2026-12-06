"""Local exports of an already-authorized employee activity timeline."""

from __future__ import annotations

import csv
import math
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Callable

from kraken_manager.infrastructure.reports.service import _safe_tabular_text

COLUMNS = (
    "Сотрудник",
    "Фактическое время",
    "Время записи",
    "Записал",
    "Задача",
    "Проект",
    "Действие",
    "Состояние",
    "Часы",
    "Комментарий",
    "Начало периода",
    "Конец периода",
)
_ACTIONS = {
    "add_item": "Добавлена задача",
    "apply_template": "Добавлена из шаблона",
    "assign": "Назначен исполнитель",
    "bulk_assign": "Назначен исполнитель",
    "record_progress": "Записан прогресс",
    "revise_item": "Изменены параметры",
    "move_item": "Изменено состояние",
    "satisfy_criterion": "Подтверждён критерий",
    "link_execution": "Добавлена связь с заданием",
    "manual_completed": "Выполнение внесено вручную",
    "schedule": "Изменены сроки или исполнитель",
    "start": "Начата работа",
    "submit": "Сдано на приёмку",
    "return": "Возвращено на доработку",
    "reopen": "Открыто повторно",
    "archive": "Отправлено в архив",
    "restore": "Восстановлено из архива",
    "accept": "Принято",
    "complete": "Выполнено",
    "block": "Работа заблокирована",
    "cancel": "Отменено",
    "link": "Привязано задание Kraken",
    "log_time": "Учтено время",
    "comment": "Добавлен комментарий",
    "escalate": "Повышен приоритет",
}
_STATES = {
    "planned": "Запланировано",
    "running": "В работе",
    "blocked": "Заблокировано",
    "in_review": "На приёмке",
    "accepted": "Принято",
    "cancelled": "Отменено",
    "recorded_completed": "Выполнение внесено вручную",
}
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Timeline text must be a string")
    if _INVALID_XML.search(value) or len(value) > 32766:
        raise ValueError("Timeline text contains unsupported characters or exceeds the spreadsheet cell limit")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    return str(_safe_tabular_text(value))


def _entries(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, Mapping) for item in value):
        raise ValueError("Timeline entries must be a list of objects")
    return list(value)


def _date(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Timeline timestamp must be an ISO date")
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Timeline timestamps must include a timezone")
    return result


def rows(report: Mapping[str, object], *, start: datetime, end: datetime) -> list[tuple[object, ...]]:
    """Keep reported order and filter inclusively by actual time, not recording time."""
    if start.utcoffset() is None or end.utcoffset() is None or end < start:
        raise ValueError("Select an ordered, timezone-aware period")
    people = {person["id"]: person["name"] for person in _entries(report["employees"])}
    result = []
    tasks = _entries(report["tasks"])

    def append(task, employee, event):
        at = _date(event["at"])
        if not start <= at <= end:
            return
        recorded = _date(event["recorded_at"])
        hours = event["hours"]
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours):
            raise ValueError("Timeline hours must be finite numbers")
        action, state = event["action"], event["state"]
        if not isinstance(action, str) or not isinstance(state, str):
            raise ValueError("Timeline action and state must be strings")
        result.append(
            tuple(
                _text(value) if index != 8 else value
                for index, value in enumerate(
                    (
                        employee,
                        at.astimezone(start.tzinfo).isoformat(sep=" "),
                        recorded.astimezone(start.tzinfo).isoformat(sep=" "),
                        event["actor"],
                        task["title"],
                        task["project_name"],
                        _ACTIONS.get(action, action),
                        _STATES.get(state, state),
                        hours,
                        event.get("comment"),
                        start.isoformat(sep=" "),
                        end.isoformat(sep=" "),
                    )
                )
            )
        )

    for task in tasks:
        employee = task["performer_id"]
        if employee not in people:
            raise ValueError("Timeline employee is absent from the authorized roster")
        for event in _entries(task["events"]):
            append(task, people[employee], event)

    seen = set()
    for task in (*tasks, *_entries(report.get("queue", ()))):
        identity = (task.get("plan_id"), task.get("item_id"))
        if identity != (None, None) and identity in seen:
            continue
        seen.add(identity)
        for key, action in (("comments", "comment"), ("automation", "escalate")):
            for event in _entries(task.get(key, ())):
                notes = (
                    event.get("text")
                    if action == "comment"
                    else ("Просрочено назначение" if event.get("reason") == "assignment" else "Просрочено выполнение")
                )
                append(
                    task,
                    "",
                    {
                        "at": event["at"],
                        "recorded_at": event["at"],
                        "actor": event["actor"],
                        "action": action,
                        "state": "",
                        "hours": 0,
                        "comment": notes,
                    },
                )
    return result


def _write_atomic(destination: str | Path, writer: Callable[[Path], None]) -> Path:
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        writer(temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def write_csv(destination: str | Path, report: Mapping[str, object], *, start: datetime, end: datetime) -> Path:
    data = rows(report, start=start, end=end)

    def write(path: Path) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(data)

    return _write_atomic(destination, write)


def write_xlsx(destination: str | Path, report: Mapping[str, object], *, start: datetime, end: datetime) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    data = rows(report, start=start, end=end)

    def write(path: Path) -> None:
        workbook = Workbook()
        try:
            sheet = workbook.active
            sheet.title = "Действия сотрудников"
            sheet.append(COLUMNS)
            sheet.freeze_panes = "A2"
            for index, width in enumerate((26, 32, 32, 26, 42, 28, 35, 22, 12, 60, 32, 32), 1):
                sheet.column_dimensions[get_column_letter(index)].width = width
            for cell in sheet[1]:
                cell.font = Font(bold=True)
            for row in data:
                sheet.append(row)
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                row[8].number_format = "0.00"
            sheet.auto_filter.ref = sheet.dimensions
            workbook.save(path)
        finally:
            workbook.close()

    return _write_atomic(destination, write)
