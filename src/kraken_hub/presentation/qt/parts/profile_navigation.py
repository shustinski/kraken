"""Read-only navigation from personal activity to an exact project object."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kraken_manager.domain.work_reference import DepartmentTaskReference, WorkReference
from kraken_manager.presentation.qt import ObjectPropertiesSnapshot
from kraken_manager.presentation.qt.models import ProjectListItem
from kraken_manager.presentation.qt.layer_management_parts.module_state import _STATE_LABELS
from kraken_manager.presentation.qt.layer_management_parts.format_scalar import _local_timestamp
from kraken_hub.presentation.qt.parts.event_matches_node import _history_entries
from kraken_hub.presentation.qt.parts.pipeline_snapshot import _OPERATION_TITLES, _STATE_TITLES

if TYPE_CHECKING:
    from kraken_hub.presentation.qt.manager_app import DesktopController
    from kraken_manager.domain.work_orders import WorkOrder
    from kraken_manager.domain.workflows import PluginJob, ReviewBatch


def open_profile_target(controller: DesktopController, row: dict[str, object]) -> bool:
    """Select the referenced project/layer and show work details without launching it."""
    try:
        project_id = str(row.get("project_id") or "")
        kind = str(row.get("target_kind") or "")
        if kind == "department_task":
            reference = DepartmentTaskReference(str(row.get("target_id") or ""))
            remote = getattr(controller.service, "remote", None)
            if not callable(getattr(remote, "department_get_task", None)):
                raise ValueError("Подключитесь к серверу, чтобы открыть задачу отдела")
            controller.open_department_task_reference(reference)
            return True
        if not project_id:
            raise ValueError("У записи нет доступного проекта")
        if kind not in {"project", "layer", "work_order", "job", "review_batch", "planned_work"}:
            raise ValueError("Переход к этому типу объекта недоступен")
        project = controller.service.get_project(project_id)
        if project is None:
            raise ValueError("Проект больше не доступен")
        source = row.get("source")
        if source in ("local", "remote") and hasattr(controller.service, "is_remote_project"):
            if controller.service.is_remote_project(project_id) != (source == "remote"):
                raise ValueError("Расположение проекта изменилось. Обновите профиль")
        layer_id = str(row.get("layer_id") or "")
        target = None
        reference = None
        if kind == "planned_work":
            reference = WorkReference(project_id, str(row.get("plan_id") or ""), str(row.get("target_id") or ""))
            plan = controller.service.get_work_plan(project_id, reference.plan_id)
            if plan is None or not any(str(item.id) == reference.item_id for item in plan.items):
                raise ValueError("Задача больше не доступна. Обновите профиль")
        if kind in {"work_order", "job", "review_batch"}:
            target_id = str(row.get("target_id") or "")
            if not target_id:
                raise ValueError("У записи нет идентификатора работы")
            method = {
                "work_order": controller.service.work_orders,
                "job": controller.service.plugin_jobs,
                "review_batch": controller.service.review_batches,
            }[kind]
            target = next(
                (
                    item
                    for item in method(projects=(project,))
                    if str(item.id) == target_id and str(item.project_id) == project_id
                ),
                None,
            )
            if target is None:
                raise ValueError("Работа больше не доступна. Обновите профиль")
            # The current record, rather than a stale activity row, owns its layer.
            layer_id = str(target.layer_id)
        if kind == "layer" and not layer_id:
            raise ValueError("У записи нет доступного слоя")
        layer = None
        if layer_id:
            layer = next(
                (item for item in controller.service.list_layers(project_id) if str(item.id) == layer_id), None
            )
            if layer is None:
                raise ValueError("Слой больше не доступен. Обновите профиль")

        controller.open_project(
            ProjectListItem(project_id, project.name, project.width, project.height),
            setup_workspace=False,
        )
        if controller._project_id != project_id or controller._workspace is None:
            raise ValueError("Не удалось открыть нужный проект")
        workspace = controller._workspace
        if layer is not None:
            item = workspace.layer_model.layer_by_id(layer_id)
            if item is None:
                raise ValueError("Слой отсутствует в открытом проекте")
            for index in range(workspace.layer_tabs.count()):
                if str(workspace.layer_tabs.tabData(index)) == layer_id:
                    workspace.layer_tabs.setCurrentIndex(index)
                    break
            # Re-select explicitly: a previously current tab may not emit a signal.
            controller._select_layer(workspace, project_id, item)
        if target is not None:
            controller._open_properties(_work_snapshot(controller, kind, target, project.name, layer.name))
        elif reference is not None:
            controller.open_work_planning(reference=reference)
        return True
    except Exception as exc:
        controller._error(f"Не удалось открыть запись профиля: {exc}")
        return False


def _work_snapshot(
    controller: DesktopController,
    kind: str,
    target: WorkOrder | PluginJob | ReviewBatch,
    project_name: str,
    layer_name: str,
) -> ObjectPropertiesSnapshot:
    if kind == "work_order":
        title = target.kind.title
    elif kind == "job":
        title = _OPERATION_TITLES.get(target.capability, "Задание плагина")
    else:
        title = "Проверка векторов"
    state = str(target.state.value)
    properties: list[tuple[str, object]] = [
        ("Проект", project_name),
        ("Слой", layer_name),
        ("Состояние", _STATE_TITLES.get(state, _STATE_LABELS.get(state, state))),
        ("Создан", target.created_at),
        ("Изменён", target.updated_at),
    ]
    if kind == "job":
        properties.append(("Прогресс", f"{target.progress * 100:.0f} %"))
        if target.error:
            properties.append(("Ошибка", target.error))
    else:
        properties.append(("Кадры", target.frame_count if kind == "work_order" else len(target.items)))
        if target.instructions:
            properties.append(("Инструкции", target.instructions))
        if target.due_at is not None:
            properties.append(("Срок", _local_timestamp(target.due_at.isoformat())))
    return ObjectPropertiesSnapshot(
        title=title,
        object_kind=kind,
        properties=tuple(properties),
        history_loader=lambda: _history_entries(
            controller.service.history(target.project_id, scope_id=str(target.id)),
        ),
    )
