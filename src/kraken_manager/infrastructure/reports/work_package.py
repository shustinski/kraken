"""Readable, reference-only work packages from an already authorized plan snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from kraken_core.safe_files import contained_path
from kraken_manager.domain.common import DomainValidationError, utc_now, validate_uuid
from kraken_manager.domain.planning import WorkItem, WorkPlan
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.filesystem._atomic import atomic_write_bytes


_README = """Пакет работ Kraken

Откройте tasks.txt, чтобы прочитать задания, сроки и критерии приёмки.
work-package.json содержит те же сведения в машиночитаемом виде. Оба файла
используют UTF-8. Даты в манифесте записаны с часовым поясом в формате ISO 8601.

Данные соответствуют ревизии плана, указанной в пакете. Чтобы увидеть текущее
состояние задачи, откройте её ссылку через «Управление → Открыть задачу по ссылке».
Для этого нужны действующие права на проект.

В пакете перечислены зависимости и вехи выбранных задач. Для связанных задач
вне пакета указаны номер, название и ссылка.

Поле evidence хранит точные идентификаторы версий результатов для приёмки
(режим reference-only). Файлы этих версий доступны в Kraken по правам проекта.
"""

_STATES = {
    "planned": "Запланировано",
    "running": "В работе",
    "blocked": "Заблокировано",
    "in_review": "На проверке",
    "accepted": "Принято",
    "cancelled": "Отменено",
}


def _date(value: datetime | None) -> str:
    return value.isoformat() if value is not None else "не задано"


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unsupported work package value: {type(value).__name__}")


def _task_lines(
    item: WorkItem,
    plan: WorkPlan,
    performers: Mapping[str, str],
    layers: Mapping[str, str],
    titles: Mapping[str, str],
) -> list[str]:
    reference = WorkReference(plan.project_id, plan.id, item.id)
    lines = [
        "",
        f"{reference.short_label} — {item.title}",
        str(reference),
        f"Состояние {_STATES[item.state]} · Приоритет {item.priority}",
        f"Описание: {item.description or 'не задано'}",
    ]
    if item.assignment:
        key = item.assignment.performer_id
        lines.append(f"Исполнитель: {performers.get(key, key)} ({key})")
    else:
        lines.append("Исполнитель: не назначен")
    lines.extend(
        [
            f"Плановое начало: {_date(item.estimate.planned_start)}",
            f"Плановое завершение: {_date(item.estimate.planned_finish)}",
            f"Оценка трудоёмкости: {item.estimate.effort_hours:g} ч",
            "Слои: " + (", ".join(f"{layers.get(key, key)} ({key})" for key in item.scope.layer_ids) or "не заданы"),
            "Кадры: " + (", ".join(item.scope.frame_ids) or "не заданы"),
        ]
    )
    if item.scope.region is not None:
        lines.append(f"Область {item.scope.region} · Система координат {item.scope.coordinate_system}")
    if item.parent_id:
        lines.append(f"Родительская задача: {titles[item.parent_id]} ({item.parent_id})")
    if item.blocking_reason:
        lines.append(f"Причина блокировки: {item.blocking_reason}")
    lines.append("Требования приёмки:")
    for criterion in item.criteria:
        required = "обязательное" if criterion.required else "необязательное"
        status = "выполнено" if criterion.satisfied else "не выполнено"
        lines.append(f"- {criterion.description} ({required}, {status})")
        for version in criterion.evidence_version_ids:
            lines.append(f"  Версия доказательства: {version}")
    if not item.criteria:
        lines.append("- не заданы")
    return lines


def write_work_package(
    destination: Path | str,
    plan: WorkPlan,
    *,
    item_ids: tuple[str, ...] | None = None,
    project_name: str | None = None,
    performer_names: Mapping[str, str] | None = None,
    layer_names: Mapping[str, str] | None = None,
) -> Path:
    """Atomically replace a ZIP in an existing chosen directory; include no blobs.

    None selects the entire plan; an explicit selection must be nonempty,
    unique and contained in this snapshot. Authorization belongs to the caller.
    """
    requested = tuple(item.id for item in plan.items) if item_ids is None else tuple(item_ids)
    titles = {item.id: item.title for item in plan.items}
    selected = {validate_uuid(key) for key in requested}
    if not selected or len(selected) != len(requested) or not selected <= titles.keys():
        raise DomainValidationError("Выберите существующие задачи плана без повторений")
    output = Path(destination)
    if output.suffix.lower() != ".zip":
        raise DomainValidationError("Пакет работ должен иметь расширение .zip")
    output = contained_path(output.parent, (output.name,))
    performers, layers = performer_names or {}, layer_names or {}
    items = tuple(item for item in plan.items if item.id in selected)
    dependencies = tuple(edge for edge in plan.dependencies if selected & {edge.predecessor_id, edge.successor_id})
    milestones = tuple(milestone for milestone in plan.milestones if selected.intersection(milestone.item_ids))
    related = {key for edge in dependencies for key in (edge.predecessor_id, edge.successor_id)}
    related.update(key for milestone in milestones for key in milestone.item_ids)
    related.update(item.parent_id for item in items if item.parent_id is not None)
    related.update(item.id for item in plan.items if item.parent_id in selected)
    related.difference_update(selected)
    task_data = []
    for item in items:
        reference = WorkReference(plan.project_id, plan.id, item.id)
        task_data.append(
            {
                **asdict(item),
                "link": str(reference),
                "short_label": reference.short_label,
                "performer_name": performers.get(item.assignment.performer_id) if item.assignment else None,
                "layer_names": {key: layers[key] for key in item.scope.layer_ids if key in layers},
            }
        )
    manifest = {
        "schema_version": 1,
        "format": "kraken-work-package",
        "exported_at": utc_now(),
        "project": {"id": plan.project_id, "name": project_name},
        "plan": {
            "id": plan.id,
            "title": plan.title,
            "revision": plan.revision,
            "state": plan.state,
            "updated_at": plan.updated_at,
        },
        "selected_item_ids": [item.id for item in items],
        "items": task_data,
        "dependencies": [asdict(edge) for edge in dependencies],
        "milestones": [asdict(milestone) for milestone in milestones],
        "related_items": [
            {"id": item.id, "title": item.title, "link": str(WorkReference(plan.project_id, plan.id, item.id))}
            for item in plan.items
            if item.id in related
        ],
        "evidence": {
            "mode": "reference-only",
            "files_included": False,
            "version_ids": sorted(
                {version for item in items for criterion in item.criteria for version in criterion.evidence_version_ids}
            ),
        },
    }
    lines = [
        f"Пакет работ — {project_name or plan.project_id}",
        f"План {plan.title} · Ревизия {plan.revision}",
        "Точные версии результатов для приёмки перечислены в пакете. Файлы доступны в Kraken.",
    ]
    for item in items:
        lines.extend(_task_lines(item, plan, performers, layers, titles))
    if dependencies:
        lines.extend(["", "Зависимости (в том числе задачи вне пакета):"])
        for edge in dependencies:
            lines.append(
                f"- {titles[edge.successor_id]} ({edge.successor_id}) требует "
                f"{titles[edge.predecessor_id]} ({edge.predecessor_id})"
            )
    if milestones:
        lines.extend(["", "Контрольные точки:"])
        for milestone in milestones:
            lines.append(f"- {milestone.title} · Срок {_date(milestone.due_at)}")
            lines.extend(f"  {titles[key]} ({key})" for key in milestone.item_ids)
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", _README)
        archive.writestr("work-package.json", json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default))
        archive.writestr("tasks.txt", "\n".join(lines) + "\n")
    atomic_write_bytes(output, buffer.getvalue())
    return output
