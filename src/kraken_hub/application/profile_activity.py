"""Personal work and a bounded activity feed from accessible project backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace

from kraken_hub.application.remote_error import RemoteServerError
from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.errors import AuthenticationRequiredError
from kraken_manager.domain.identity import Permission
from kraken_manager.domain.work_orders import WorkKind


_STATES = {
    "issued": "Выдано", "running": "Выполняется", "completed": "Завершено",
    "cancelled": "Отменено", "queued": "В очереди", "succeeded": "Завершено",
    "failed": "Ошибка", "planned": "Запланировано", "blocked": "Заблокировано",
    "in_review": "На проверке", "accepted": "Принято", "awaiting_acceptance": "Ожидает принятия",
    "changes_requested": "На доработке", "draft": "Черновик", "partially_returned": "Возвращено частично",
    "waiting_for_user": "Ожидает пользователя", "staging": "Подготовка файлов",
    "importing": "Импорт результата", "partial": "Частичный результат",
    "awaiting_authorization": "Ожидает разрешения", "recovery_required": "Требуется восстановление",
}
_ACTIONS = {
    "ProjectCreated": "Создан проект", "ProjectRenamed": "Переименован проект",
    "ProjectArchived": "Проект архивирован", "ProjectRestored": "Проект восстановлен",
    "LayerCreated": "Создан слой", "LayerRenamed": "Переименован слой",
    "LayerArchived": "Слой архивирован", "LayerRestored": "Слой восстановлен",
    "LayerReordered": "Изменён порядок слоя",
    "RepresentationCreated": "Добавлено представление", "RepresentationRenamed": "Переименовано представление",
    "ArtifactSeriesCreated": "Добавлен файл", "ArtifactVersionCreated": "Создана версия файла",
    "ArtifactVersionActivated": "Выбрана версия файла", "ExternalArtifactVersionAdded": "Добавлена версия файла",
    "NoteCreated": "Добавлена заметка", "NoteRevised": "Изменена заметка",
    "WorkOrderIssued": "Выдана работа", "WorkOrderStarted": "Запущена работа",
    "WorkOrderCompleted": "Работа завершена", "WorkOrderCancelled": "Работа отменена",
    "ReviewBatchCreated": "Создано задание на проверку", "ReviewBatchIssued": "Выдано задание на проверку",
    "ReviewBatchAccepted": "Принят результат проверки", "ReviewReturnCommitted": "Загружен результат проверки",
    "ReviewChangesRequested": "Запрошена доработка", "ReviewBatchCancelled": "Отменена проверка",
    "PluginJobCreated": "Создано задание плагина", "PluginResultImported": "Импортирован результат плагина",
    "PluginJobFailed": "Задание плагина завершилось ошибкой", "PluginJobCancelled": "Отменено задание плагина",
    "LayerPipelineActionRequested": "Запущено действие конвейера", "LayerPipelineActionRemoved": "Удалено действие конвейера",
    "KarakalAnalysisPublished": "Опубликован анализ Karakal", "ProjectRoleAssigned": "Назначена роль",
    "ProjectRoleRevoked": "Отозвана роль", "WorkPlanCreated": "Создан план работ",
    "WorkPlanUpdated": "Обновлён план работ", "WorkPlanItemAdded": "Добавлена задача в план",
}
_CAPABILITIES = {
    "frames.vectorize.v1": "Векторизация", "model.train.v1": "Обучение модели",
    "frames.stitch.v1": "Сшивка", "frames.review.v1": "Проверка векторов",
    "frames.dataset.prepare.v1": "Подготовка набора данных", "dataset.model.train.v1": "Обучение модели",
    "frames.binary-segment.v1": "Сегментация", "frames.binary-segment.v2": "Сегментация",
    "frames.confidence.v1": "Оценка достоверности", "layer.confidence.analyze.v1": "Анализ достоверности",
}
_DEPARTMENT_ACTIONS = {
    "add_item": "Создана задача", "assign": "Назначен исполнитель", "schedule": "Назначена задача",
    "redistribute": "Перераспределена задача", "move_item": "Изменено состояние задачи",
    "comment": "Добавлен комментарий", "log_time": "Учтено время", "record_progress": "Обновлён прогресс",
    "start": "Начата задача", "block": "Задача заблокирована", "submit": "Задача передана на проверку",
    "accept": "Задача принята", "return": "Задача возвращена", "cancel": "Задача отменена",
    "archive": "Задача архивирована", "restore": "Задача восстановлена", "complete": "Задача завершена",
}


def _text_time(value: object) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value or "")


def _sort_time(row: Mapping[str, str]) -> datetime:
    value = row["time"]
    if not value:
        return datetime.min.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


def _row(project, *, title, kind, identifier, layer_id="", time="", state="", **extra):
    return {
        "title": title, "project_id": str(project["id"]), "project_name": str(project["name"]),
        "source": str(project.get("source", "")),
        "layer_id": str(layer_id or ""), "target_id": str(identifier or ""), "target_kind": kind,
        "time": _text_time(time), "state": _STATES.get(str(state), str(state)), **extra,
    }


def _event_row(project, event, layers, targets):
    payload = event.payload
    nested = next((payload[key] for key in ("work_order", "job", "batch")
                   if isinstance(payload.get(key), Mapping)), {})
    payload = {**nested, **payload}
    layer_id = str(payload.get("layer_id") or "")
    kind, identifier = "project", str(project["id"])
    target = None
    for field, target_kind in (("work_order_id", "work_order"), ("plugin_job_id", "job"),
                               ("review_batch_id", "review_batch")):
        candidate = payload.get(field)
        if candidate:
            target = targets.get((target_kind, str(candidate)))
            kind, identifier = (target_kind, str(candidate)) if target else ("", "")
            break
    else:
        if nested.get("id"):
            target_kind = "work_order" if "work_order" in payload else "job" if "job" in payload else "review_batch"
            target = targets.get((target_kind, str(nested["id"])))
            kind, identifier = (target_kind, str(nested["id"])) if target else ("", "")
    if target is not None:
        layer_id = str(target.layer_id)
    elif kind == "project" and layer_id:
        kind, identifier = ("layer", layer_id) if layer_id in layers else ("", "")
    if layer_id and layer_id not in layers:
        kind, identifier = "", ""
    title = _ACTIONS.get(event.event_type)
    if event.event_type == "WorkOrderRecordedV1":
        title = {"issue": "Выдана работа", "cancel": "Отменена работа", "complete": "Завершена работа",
                 "start": "Запущена работа", "register": "Зарегистрирована работа"}.get(
                     str(payload.get("operation")).split(":", 1)[0], "Обновлена работа")
    if event.event_type.startswith("work_plan."):
        title = _DEPARTMENT_ACTIONS.get(event.event_type.removeprefix("work_plan."), "Обновлён план работ")
    if title is None:
        title = "Изменение в проекте"
    arguments = payload.get("command", {}).get("arguments", {})
    item_id = str(arguments.get("item_id") or "")
    if item_id and event.event_type.startswith("work_plan."):
        plan_id = str(payload.get("plan_id") or payload.get("plan", {}).get("id") or arguments.get("plan_id") or "")
        item = targets.get(("planned_work", f"{plan_id}:{item_id}"))
        return _row(project, title=f"{title} — {item.title if item else project['name']}",
                    kind="planned_work" if item else "", identifier=item_id, plan_id=plan_id, time=event.recorded_at)
    name = str(payload.get("name") or payload.get("title") or layers.get(layer_id) or project["name"])
    return _row(project, title=f"{title} — {name}", kind=kind, identifier=identifier,
                layer_id=layer_id, time=event.recorded_at)


def load_activity(service, session, projects: Sequence[Mapping[str, object]], *,
                  remote_principal_id: str | None = None) -> dict[str, list]:
    """Read the current identity separately for each catalog; never broaden project scope."""
    result: dict[str, list] = {"assigned": [], "issued": [], "recent": [], "warnings": []}
    standalone_remote = callable(getattr(service, "current_principal", None))
    remote = service if standalone_remote else getattr(service, "remote", None)
    local = None if standalone_remote else getattr(service, "local", service)
    local_principal = session.principal
    resolver = getattr(local, "resolve_session", None)
    if callable(resolver):
        local_principal = resolver(session.token)
        if local_principal is None or not local_principal.active or local_principal.id != session.principal.id:
            raise AuthenticationRequiredError("Локальная сессия больше не действительна")
    remote_principal = None
    remote_failed = remote_principal_id == ""
    current_remote_principal = getattr(remote, "current_principal", None)
    if not remote_failed and callable(current_remote_principal):
        try:
            remote_principal = current_remote_principal()
        except (RemoteServerError, OSError):
            remote_failed = True
            result["warnings"].append("Не удалось загрузить серверную активность. Проверьте подключение и обновите профиль.")
    if remote_principal is not None and (remote_principal_id is not None
                                        and str(remote_principal.id) != remote_principal_id or any(
        project.get("source") == "remote" and project.get("principal_id")
        and str(project["principal_id"]) != str(remote_principal.id) for project in projects
    )):
        remote_failed = True
        result["warnings"].append("Серверная учётная запись изменилась. Обновите профиль.")
    for project in projects:
        project_id = str(project["id"])
        source = project.get("source")
        is_remote = source == "remote" if source else standalone_remote or (
            callable(getattr(service, "is_remote_project", None)) and service.is_remote_project(project_id)
        )
        if is_remote and (remote_failed or remote is None):
            continue
        backend = remote if is_remote else local
        if backend is None:
            raise ValueError("Для проекта не найден источник данных")
        principal_for = getattr(service, "project_session_principal", None)
        principal = remote_principal if is_remote else local_principal
        if principal is None:
            principal = principal_for(project_id, session.principal) if principal_for else session.principal
        if not is_remote:
            allowed = (AuthorizationPolicy().decide(
                principal=principal, storage=backend.profile, permission=Permission.VIEW_PROJECT,
                roles=backend.project_roles(project_id, principal.id),
            ).allowed if hasattr(backend, "profile") else
                Permission.VIEW_PROJECT in backend.project_permissions(project_id, principal))
            if not allowed:
                continue
        principal_id = str(principal.id)
        if project.get("principal_id") and str(project["principal_id"]) != principal_id:
            result["warnings"].append(f"Учётная запись для проекта «{project['name']}» изменилась. Обновите профиль.")
            continue
        list_performers = getattr(backend, "list_performers", None)
        performers = (list_performers(include_archived=True, principal_ids=(principal_id,))
                      if callable(list_performers) else backend.list_project_performers(project_id, include_archived=True))
        assigned_ids = {str(person.id) for person in performers if str(person.principal_id or "") == principal_id}
        layers = {str(layer.id): layer.name for layer in backend.list_layers(project_id, include_archived=True)}
        scope = (SimpleNamespace(id=project_id),)
        orders = tuple(backend.work_orders(projects=scope))
        reviews = tuple(backend.review_batches(projects=scope))
        jobs = tuple(backend.plugin_jobs(projects=scope))
        targets = {(kind, str(item.id)): item for kind, entries in (
            ("work_order", orders), ("review_batch", reviews), ("job", jobs),
        ) for item in entries if str(item.project_id) == project_id}
        linked_reviews = {str(order.related_batch_id) for order in orders if order.related_batch_id}
        linked_jobs = {str(order.related_job_id) for order in orders if order.related_job_id}
        for kind, entries in (("work_order", orders), ("review_batch", reviews), ("job", jobs)):
            for item in entries:
                if str(item.project_id) != project_id:
                    continue
                if (kind == "review_batch" and str(item.id) in linked_reviews
                        or kind == "job" and str(item.id) in linked_jobs):
                    continue
                creator = str(item.actor_principal_id if kind == "job" else item.created_by)
                assigned = kind != "job" and str(item.assignee_id) in assigned_ids
                if not assigned and creator != principal_id:
                    continue
                if kind == "work_order":
                    title = WorkKind(item.kind).title
                elif kind == "review_batch":
                    title = "Проверка векторов"
                else:
                    title = _CAPABILITIES.get(str(item.capability), "Задание обработки")
                layer_id = str(item.layer_id)
                title += " — " + str(layers.get(layer_id, project["name"]))
                row = _row(project, title=title, kind=kind if layer_id in layers else "", identifier=item.id,
                           layer_id=layer_id, time=item.updated_at, state=item.state)
                if assigned:
                    result["assigned"].append(row)
                if creator == principal_id:
                    result["issued"].append(row)
        list_plans = getattr(backend, "list_work_plans", None)
        if list_plans is not None:
            for plan in list_plans(project_id):
                for item in plan.items:
                    targets[("planned_work", f"{plan.id}:{item.id}")] = item
                    if item.assignment is not None and str(item.assignment.performer_id) in assigned_ids:
                        result["assigned"].append(_row(
                            project, title=f"{item.title} — {plan.title}", kind="planned_work", identifier=item.id,
                            time=plan.updated_at, state=item.state, plan_id=str(plan.id),
                        ))
        for event in backend.recent_own_history(project_id, principal):
            if str(getattr(event.actor, "principal_id", "")) == principal_id:
                result["recent"].append(_event_row(project, event, layers, targets))
    if remote is not None and not remote_failed and callable(getattr(remote, "department_profile_activity", None)):
        try:
            activity = remote.department_profile_activity()
        except (RemoteServerError, OSError):
            result["warnings"].append("Не удалось загрузить задачи отдела. Проверьте подключение и обновите профиль.")
        else:
            for group in ("assigned", "issued", "recent"):
                for task in activity[group]:
                    title = str(task["title"])
                    if group == "recent":
                        action = _DEPARTMENT_ACTIONS.get(task["action"], "Обновлена задача")
                        title = f"{action} — {title}"
                    result[group].append(_row(
                        {"id": "", "name": "Отдел", "source": "remote"}, title=title, kind="department_task",
                        identifier=task["item_id"], time=task["updated_at"], state=task["state"],
                    ))
    for name in ("assigned", "issued", "recent"):
        result[name].sort(key=_sort_time, reverse=True)
    result["recent"] = result["recent"][:5]
    return result
