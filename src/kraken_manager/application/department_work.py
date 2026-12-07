"""One department per server, using the shared event store and normal work plans."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from itertools import chain
from math import isfinite
from uuid import UUID, uuid5

from kraken_manager.application.errors import AuthorizationError, ConflictError, NotFoundError
from kraken_manager.application.planning import PLAN_EVENT_TYPES, WorkPlanningService
from kraken_manager.application.ports import EventStore
from kraken_manager.application.work_plan_analytics import WorkPlanAnalytics
from kraken_manager.domain.common import DomainValidationError, ProjectId, as_utc, require_non_empty, validate_uuid
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.identity import Performer, Principal
from kraken_manager.domain.planning import (
    WorkAssignment,
    WorkEstimate,
    WorkItem,
    WorkItemState,
    WorkPlan,
    WorkPlanState,
)

DEPARTMENT_SCOPE = ProjectId("f84c770a-cc31-5c30-9b1c-af04ec884972")
_PLAN_ID = "a862de07-5367-5b82-b34c-c3379b87e3c3"
_ROSTER = "department:roster"
_MEMBERSHIP = "department.membership_changed"
_CAPACITY = "department.capacity_changed"
_ESCALATION = "work_plan.escalate_overdue"
_BULK_ASSIGNMENT = "work_plan.bulk_assign"
_AUTOMATION_SETTINGS = "department:automation"
MANAGEMENT_COMMANDS = frozenset({"schedule", "accept", "return", "reopen", "cancel", "link", "archive", "restore"})
TASK_REASON_REQUIRED = frozenset({"block", "return", "reopen", "cancel"})
_STATES = {
    "start": WorkItemState.RUNNING,
    "block": WorkItemState.BLOCKED,
    "submit": WorkItemState.IN_REVIEW,
    "accept": WorkItemState.ACCEPTED,
    "return": WorkItemState.RUNNING,
    "reopen": WorkItemState.RUNNING,
    "cancel": WorkItemState.CANCELLED,
}


def _hours(value, *, maximum=1_000_000):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not isfinite(value)
        or not 0 <= value <= maximum
    ):
        raise DomainValidationError("Укажите допустимое количество часов")
    return float(value)


def _text(value, *, required=False):
    if not isinstance(value, str) or len(value) > 4000 or (required and not value.strip()):
        raise DomainValidationError("Укажите причину или комментарий до 4000 символов")
    return value.strip()


def _priority(value):
    if type(value) is not int or value < 0:
        raise DomainValidationError("Приоритет должен быть целым неотрицательным числом")
    return value


def _date(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DomainValidationError("Дата должна быть задана с часовым поясом")
    try:
        return as_utc(datetime.fromisoformat(value))
    except ValueError as exc:
        raise DomainValidationError("Дата должна быть задана с часовым поясом") from exc


class DepartmentWork:
    scope_id = DEPARTMENT_SCOPE
    plan_id = _PLAN_ID

    def __init__(self, events: EventStore) -> None:
        self.events = events

    def get_task(
        self,
        item_id: str,
        *,
        actor: Principal,
        manager: bool,
        at: datetime,
        performer: Performer | None = None,
    ) -> dict:
        """Read one manual task and its full history after checking its current assignment."""
        item_id = validate_uuid(item_id, field="item_id")
        # Authorization and projection use the same snapshot, including reassignment.
        events = self.events.load_stream(WorkPlanningService.stream_id(_PLAN_ID))
        if not events:
            raise NotFoundError("Задача отдела не найдена")
        plan = WorkPlan.from_dict(events[-1].payload)
        if plan.id != _PLAN_ID or plan.project_id != self.scope_id:
            raise DomainValidationError("План не относится к задачам отдела")
        item = next((work for work in plan.items if work.id == item_id), None)
        if item is None:
            raise NotFoundError("Задача отдела не найдена")
        if not manager and (
            performer is None
            or not performer.active
            or performer.principal_id != actor.id
            or item.assignment is None
            or item.assignment.performer_id != performer.id
            or item.assignment.principal_id != actor.id
            or not self.is_current_member(performer.id)
        ):
            raise AuthorizationError("Задача назначена другому сотруднику")
        report = WorkPlanAnalytics.report(
            events,
            project_id=self.scope_id,
            as_of=at,
            start=plan.created_at,
            assume_sorted=True,
        )
        task = next((row for row in report["items"] if row["item_id"] == item_id), None)
        if task is None:
            raise NotFoundError("Задача отдела не найдена")
        return {**task, "project_id": None, "project_name": "Задачи отдела"}

    def profile_activity(self, *, actor: Principal, manager: bool, performer: Performer | None) -> dict:
        """All own manual tasks, subject to the same current visibility as get_task."""
        stream_id = WorkPlanningService.stream_id(_PLAN_ID)
        payloads = self.events.latest_project_payloads(self.scope_id, stream_prefix=stream_id, event_types=PLAN_EVENT_TYPES)
        result = {"assigned": [], "issued": [], "recent": []}
        if not payloads:
            return result
        plan = WorkPlan.from_dict(payloads[0])
        if plan.id != _PLAN_ID or plan.project_id != self.scope_id:
            raise DomainValidationError("План не относится к задачам отдела")
        member = bool(performer and performer.active and performer.principal_id == actor.id
                      and self.is_current_member(performer.id))
        visible = {}
        for item in plan.items:
            assigned = bool(member and item.assignment and item.assignment.performer_id == performer.id
                            and item.assignment.principal_id == actor.id)
            if not manager and not assigned:
                continue
            row = {"item_id": item.id, "title": item.title, "state": item.state.value,
                   "updated_at": plan.created_at.isoformat()}
            visible[item.id] = row
            if assigned:
                result["assigned"].append(row)
        facts = self.events.profile_plan_facts(self.scope_id, stream_id, actor.id, tuple(visible))
        for item_id, row in visible.items():
            row["updated_at"] = facts["updated"].get(item_id, row["updated_at"])
            if item_id in facts["created"]:
                result["issued"].append(row)
        result["recent"] = [{**visible[event["item_id"]], **event} for event in facts["recent"]]
        return result

    @staticmethod
    def _overdue_preview(plan, at):
        rows = []
        for item in plan.items:
            if item.state in {WorkItemState.ACCEPTED, WorkItemState.CANCELLED}:
                continue
            candidates = []
            if item.assignment is None and item.estimate.response_due_at is not None:
                candidates.append((item.estimate.response_due_at, "assignment"))
            if item.estimate.planned_finish is not None:
                candidates.append((item.estimate.planned_finish, "delivery"))
            due, reason = min(candidates) if candidates else (None, None)
            if due is None:
                status = "no_due"
            elif due >= at:
                status = "not_due"
            else:
                status = "already_urgent" if item.priority >= 2 else "overdue"
            rows.append({"item_id": item.id, "title": item.title, "status": status, "reason": reason})
        return rows

    def preview_overdue(self, *, at):
        options = {"as_of": at.isoformat(), "automatic": self.overdue_automatic()}
        try:
            plan = WorkPlanningService(self.events).load(_PLAN_ID)
        except NotFoundError:
            return options | {"revision": None, "tasks": []}
        return options | {"revision": plan.revision, "tasks": self._overdue_preview(plan, at)}

    def overdue_automatic(self) -> bool:
        events = self.events.load_stream(_AUTOMATION_SETTINGS, latest_only=True)
        return bool(events and events[0].payload["enabled"])

    def set_overdue_automatic(self, enabled, *, actor, at):
        if not isinstance(enabled, bool):
            raise DomainValidationError("Укажите, включено ли автоматическое повышение приоритета")
        events = self.events.load_stream(_AUTOMATION_SETTINGS, latest_only=True)
        if bool(events and events[0].payload["enabled"]) == enabled:
            return
        revision = events[0].revision if events else 0
        event = EventEnvelope.create(
            stream_id=_AUTOMATION_SETTINGS, project_id=self.scope_id, revision=revision + 1,
            event_type="department.overdue_policy_changed", actor=ActorSnapshot.from_principal(actor),
            payload={"enabled": enabled}, recorded_at=at,
        )
        self.events.append(_AUTOMATION_SETTINGS, expected_revision=revision, events=(event,))

    def run_overdue_cycle(self, *, at) -> list[str]:
        if not self.overdue_automatic():
            return []
        try:
            plan = WorkPlanningService(self.events).load(_PLAN_ID)
        except NotFoundError:
            return []
        system = Principal.local(
            subject="department-automation", display_name="Автоматизация отдела",
            principal_id=str(uuid5(UUID(self.scope_id), "automation")),
        )
        result = self.escalate_overdue(
            actor=system, at=at, revision=plan.revision, key=f"department-overdue:{plan.revision}",
        )
        return result["changed"]

    def escalate_overdue(self, *, actor, at, revision, key, cutoff=None):
        if type(revision) is not int or revision < 0:
            raise DomainValidationError("Нужна ревизия задач из предварительного просмотра")
        until = _date(cutoff) if cutoff is not None else None
        command = {"operation": "escalate_overdue", "arguments": {"revision": revision, "as_of": cutoff}}
        key = require_non_empty(key, field="Idempotency-Key", maximum=255)
        replay = self.events.find_by_idempotency_key(self.scope_id, key)
        if replay:
            event = replay[0]
            if event.event_type != _ESCALATION or event.actor.principal_id != actor.id or event.payload.get("command") != command:
                raise ConflictError("Ключ запроса уже был использован")
            return {"revision": event.revision - 1, "changed": list(event.payload["escalated"])}
        if until is not None and (until > at or at - until > timedelta(minutes=30)):
            raise DomainValidationError("Обновите предварительный просмотр перед применением")
        plan = WorkPlanningService(self.events).load(_PLAN_ID)
        if plan.revision != revision:
            raise ConflictError("Задачи изменились. Повторите предварительный просмотр.")
        reasons = {row["item_id"]: row["reason"] for row in self._overdue_preview(plan, until or at)
                   if row["status"] == "overdue"}
        changed = tuple(reasons)
        if not changed:
            return {"revision": revision, "changed": []}
        updated = plan.escalate_items(changed, expected_revision=revision, at=at)
        payload = updated.to_dict() | {
            "command": command, "escalated": changed, "department_action": "escalate", "escalation_reasons": reasons,
        }
        event = EventEnvelope.create(
            stream_id=WorkPlanningService.stream_id(plan.id), project_id=self.scope_id, revision=updated.revision + 1,
            event_type=_ESCALATION, payload=payload, actor=ActorSnapshot.from_principal(actor), recorded_at=at,
            idempotency_key=key,
        )
        self.events.append(event.stream_id, expected_revision=revision + 1, events=(event,))
        return {"revision": updated.revision, "changed": list(changed)}

    def _periods(self):
        periods = defaultdict(list)
        for event in self.events.load_stream(_ROSTER):
            if event.event_type != _MEMBERSHIP:
                continue
            intervals = periods[event.payload["performer_id"]]
            if event.payload["included"]:
                intervals.append((event.recorded_at, None))
            else:
                start, _ = intervals.pop()
                intervals.append((start, event.recorded_at))
        return periods

    def bulk_assign(self, item_ids, *, performer, actor, at, revision, key, project_plan=None):
        if not isinstance(item_ids, list) or not 1 <= len(item_ids) <= 100:
            raise DomainValidationError("Выберите от 1 до 100 задач")
        identifiers = tuple(validate_uuid(identifier) for identifier in item_ids)
        if len(set(identifiers)) != len(identifiers) or type(revision) is not int or revision < 0:
            raise DomainValidationError("Обновите список и выберите задачи без повторов")
        if performer is None:
            raise DomainValidationError("Исполнитель не найден")
        key = require_non_empty(key, field="Idempotency-Key", maximum=255)
        signature = {"item_ids": identifiers, "performer_id": performer.id, "revision": revision}
        project_id = project_plan.project_id if project_plan else self.scope_id
        plan_id = project_plan.id if project_plan else _PLAN_ID
        if project_plan:
            signature["plan_id"] = plan_id
        stream = WorkPlanningService.stream_id(plan_id)
        replay = self.events.find_by_idempotency_key(project_id, key)
        if replay:
            event = replay[0]
            if (
                event.event_type != _BULK_ASSIGNMENT
                or event.stream_id != stream
                or event.actor.principal_id != actor.id
                or event.payload.get("bulk_assignment") != signature
            ):
                raise ConflictError("Ключ запроса уже был использован")
            return {"changed": list(identifiers), "revision": event.revision - 1}
        if not performer.active or not self.is_current_member(performer.id):
            raise DomainValidationError("Исполнитель должен входить в действующий состав отдела")
        plan = project_plan or WorkPlanningService(self.events).load(plan_id)
        if plan.revision != revision:
            raise ConflictError("Очередь изменилась. Обновите список перед назначением.")
        updated = plan.assign_queued_items(
            identifiers, WorkAssignment(performer.id, performer.principal_id), expected_revision=revision, at=at,
        )
        event = EventEnvelope.create(
            stream_id=stream, project_id=project_id, revision=updated.revision + 1,
            event_type=_BULK_ASSIGNMENT, actor=ActorSnapshot.from_principal(actor), recorded_at=at, idempotency_key=key,
            payload=updated.to_dict() | {"bulk_assignment": signature, "department_action": "bulk_assign"},
        )
        self.events.append(event.stream_id, expected_revision=revision + 1, events=(event,))
        return {"changed": list(identifiers), "revision": updated.revision}

    def has_membership_history(self) -> bool:
        return bool(self.events.load_stream(_ROSTER, latest_only=True))

    def is_current_member(self, performer_id):
        return self._current(self._periods(), performer_id)

    def capacities(self):
        return {
            event.payload["performer_id"]: event.payload["hours"]
            for event in self.events.load_stream(_ROSTER, event_types=(_CAPACITY,))
        }

    def set_capacity(self, performer_id, hours, *, actor, at):
        if not self.is_current_member(performer_id):
            raise DomainValidationError("Исполнитель должен входить в отдел")
        last = self.events.load_stream(_ROSTER, latest_only=True)
        revision = last[0].revision
        self.events.append(
            _ROSTER,
            expected_revision=revision,
            events=(
                EventEnvelope.create(
                    stream_id=_ROSTER,
                    project_id=self.scope_id,
                    revision=revision + 1,
                    event_type=_CAPACITY,
                    actor=ActorSnapshot.from_principal(actor),
                    recorded_at=at,
                    payload={
                        "performer_id": performer_id,
                        "hours": None if hours is None else _hours(hours, maximum=24),
                    },
                ),
            ),
        )

    @staticmethod
    def _current(periods, performer_id: str) -> bool:
        intervals = periods.get(performer_id)
        return bool(intervals and intervals[-1][1] is None)

    def set_member(self, performer_id: str, included: bool, *, actor: Principal, at: datetime) -> None:
        performer_id = validate_uuid(performer_id)
        if not isinstance(included, bool):
            raise DomainValidationError("Укажите, входит ли сотрудник в отдел")
        last = self.events.load_stream(_ROSTER, latest_only=True)
        if self._current(self._periods(), performer_id) == included:
            return
        revision = last[0].revision if last else 0
        event = EventEnvelope.create(
            stream_id=_ROSTER,
            project_id=self.scope_id,
            revision=revision + 1,
            event_type=_MEMBERSHIP,
            actor=ActorSnapshot.from_principal(actor),
            recorded_at=at,
            payload={"performer_id": performer_id, "included": included},
        )
        self.events.append(_ROSTER, expected_revision=revision, events=(event,))

    def add_task(
        self,
        request: Mapping[str, object],
        performer: Performer | None,
        *,
        actor: Principal,
        at: datetime,
        key: str,
        project_plan: WorkPlan | None = None,
    ) -> dict[str, str | None]:
        if set(request) - {
            "title",
            "kind",
            "description",
            "performer_id",
            "planned_start",
            "planned_finish",
            "response_due_at",
            "completed_at",
            "hours",
            "note",
            "project_id",
            "plan_id",
            "estimated_hours",
            "priority",
            "review_required",
        }:
            raise DomainValidationError("Неизвестные поля задачи отдела")
        if request.get("performer_id") != (performer.id if performer else None):
            raise DomainValidationError("Исполнитель задачи не найден")
        raw_title = request.get("title")
        if not isinstance(raw_title, str):
            raise DomainValidationError("Введите название задачи")
        title = require_non_empty(raw_title, field="Название задачи", maximum=255)
        completed_at = _date(request.get("completed_at"))
        if completed_at is not None and performer is None:
            raise DomainValidationError("Для выполненной задачи укажите исполнителя")
        review_required = request.get("review_required", True)
        if not isinstance(review_required, bool):
            raise DomainValidationError("Укажите, требуется ли приёмка")
        hours = request.get("hours")
        if hours is not None and (
            completed_at is None
            or isinstance(hours, bool)
            or not isinstance(hours, (int, float))
            or not isfinite(hours)
            or hours < 0
        ):
            raise DomainValidationError("Часы можно указать для выполненной задачи")
        if completed_at is not None and completed_at > at:
            raise DomainValidationError("Дата выполнения ещё не наступила")
        note = request.get("note", "")
        if not isinstance(note, str) or len(note) > 4000:
            raise DomainValidationError("Комментарий должен содержать не более 4000 символов")
        estimate = WorkEstimate(
            effort_hours=_hours(request.get("estimated_hours", 0)),
            planned_start=_date(request.get("planned_start")),
            planned_finish=_date(request.get("planned_finish")),
            response_due_at=_date(request.get("response_due_at")),
        )
        project_id = project_plan.project_id if project_plan else None
        plan_id = project_plan.id if project_plan else _PLAN_ID
        if (request.get("project_id"), request.get("plan_id")) != (
            project_id,
            project_plan.id if project_plan else None,
        ):
            raise DomainValidationError("Выберите проект и его план")
        key = require_non_empty(key, field="Idempotency-Key", maximum=255)
        item_id = str(uuid5(UUID(self.scope_id), key))
        result = {"project_id": project_id, "plan_id": plan_id, "item_id": item_id}
        stream = f"work-plan:{plan_id}"
        replay = self.events.find_by_idempotency_key(project_id or self.scope_id, key)
        if replay:
            if (
                replay[0].stream_id != stream
                or replay[0].actor.principal_id != actor.id
                or replay[0].payload.get("department_request") != request
            ):
                raise ConflictError("Ключ запроса уже использован для другой задачи")
            return {**result, "revision": replay[0].payload.get("department_result_revision", replay[0].revision - 1)}
        if performer and (not performer.active or not self.is_current_member(performer.id)):
            raise DomainValidationError("Исполнитель должен входить в действующий состав отдела")

        existing = self.events.load_stream(stream, latest_only=True) if project_plan is None else ()
        plan = project_plan or (
            WorkPlan.from_dict(existing[0].payload)
            if existing
            else WorkPlan.create(self.scope_id, "Работы отдела", at=at, plan_id=_PLAN_ID)
        )
        create = project_plan is None and not existing
        expected_revision = 0 if create else plan.revision + 1
        events = []

        def record(snapshot, operation, arguments, *, effective_at=None, extra=None):
            payload = snapshot.to_dict()
            payload["command"] = {"operation": operation, "arguments": arguments}
            payload.update(extra or {})
            events.append(
                EventEnvelope.create(
                    stream_id=stream,
                    project_id=plan.project_id,
                    revision=snapshot.revision + 1,
                    event_type=f"work_plan.{operation}",
                    payload=payload,
                    actor=ActorSnapshot.from_principal(actor),
                    recorded_at=at,
                    effective_at=effective_at,
                    performer_id=performer.id if performer else None,
                    idempotency_key=key if operation == "add_item" else None,
                )
            )

        if create:
            record(plan, "created", {})
        work = WorkItem(
            id=item_id,
            title=title,
            kind=request.get("kind", "task"),
            description=request.get("description", ""),
            priority=_priority(request.get("priority", 0)),
            estimate=estimate,
            assignment=WorkAssignment(performer.id, performer.principal_id) if performer else None,
        )
        plan = plan.add_item(work, at=at, expected_revision=plan.revision)
        activate = plan.project_id == self.scope_id and plan.state is WorkPlanState.DRAFT
        self_close = completed_at is not None and plan.project_id == self.scope_id and not review_required
        record(
            plan,
            "add_item",
            {"item_id": item_id},
            extra={
                "department_request": dict(request),
                "department_note": note,
                "department_result_revision": plan.revision
                + int(activate)
                + (3 if completed_at is not None else 0)
                + int(self_close),
            },
        )
        if activate:
            plan = plan.transition(WorkPlanState.ACTIVE, at=at, expected_revision=plan.revision)
            record(plan, "transition", {"state": "active"})
        if completed_at is not None:
            plan = plan.move_item(item_id, WorkItemState.RUNNING, at=at, expected_revision=plan.revision)
            record(plan, "move_item", {"item_id": item_id, "state": "running"}, extra={"department_setup": True})
            plan = plan.record_progress(item_id, 1, float(hours or 0), at=at, expected_revision=plan.revision)
            record(
                plan,
                "record_progress",
                {"item_id": item_id},
                effective_at=completed_at,
                extra={"department_setup": True},
            )
            plan = plan.move_item(item_id, WorkItemState.IN_REVIEW, at=at, expected_revision=plan.revision)
            record(
                plan,
                "move_item",
                {"item_id": item_id, "state": "in_review"},
                effective_at=completed_at,
                extra={"department_setup": True} if self_close else {"department_completed": True},
            )
            if self_close:
                plan = plan.move_item(item_id, WorkItemState.ACCEPTED, at=at, expected_revision=plan.revision)
                record(
                    plan,
                    "move_item",
                    {"item_id": item_id, "state": "accepted"},
                    effective_at=completed_at,
                    extra={"department_completed": True},
                )
        self.events.append(stream, expected_revision=expected_revision, events=events)
        return {**result, "revision": plan.revision}

    def command(
        self,
        request,
        *,
        actor,
        manager,
        at,
        key,
        project_plan=None,
        performer=None,
        order=None,
        job=None,
        validate_acceptance=None,
    ):
        allowed = {
            "project_id",
            "plan_id",
            "item_id",
            "revision",
            "operation",
            "performer_id",
            "planned_start",
            "planned_finish",
            "response_due_at",
            "estimated_hours",
            "priority",
            "comment",
            "mention_assignee",
            "hours",
            "work_order_id",
            "plugin_job_id",
        }
        if set(request) - allowed:
            raise DomainValidationError("Неизвестные поля изменения задачи")
        operation = request.get("operation")
        if not isinstance(operation, str) or operation not in {*MANAGEMENT_COMMANDS, *_STATES, "comment", "log_time"}:
            raise DomainValidationError("Неизвестное действие с задачей")
        if operation in MANAGEMENT_COMMANDS and not manager:
            raise AuthorizationError("Действие доступно руководителю")
        plan = project_plan or WorkPlanningService(self.events).load(_PLAN_ID)
        item_id = validate_uuid(request.get("item_id"))
        item = next((work for work in plan.items if work.id == item_id), None)
        if not manager and (
            item is None
            or not item.assignment
            or item.assignment.principal_id != actor.id
            or not self.is_current_member(item.assignment.performer_id)
        ):
            raise AuthorizationError("Задача назначена другому сотруднику")
        if item is None:
            raise DomainValidationError("Задача не найдена в плане")
        if request.get("plan_id") != plan.id or request.get("project_id") != (
            None if plan.project_id == self.scope_id else plan.project_id
        ):
            raise DomainValidationError("Задача не относится к выбранному плану")
        stream = f"work-plan:{plan.id}"
        result = {"item_id": item_id, "plan_id": plan.id, "project_id": request.get("project_id")}
        key = require_non_empty(key, field="Idempotency-Key", maximum=255)
        replay = self.events.find_by_idempotency_key(plan.project_id, key)
        if replay:
            event = replay[0]
            if (
                event.stream_id != stream
                or event.actor.principal_id != actor.id
                or event.payload.get("department_command") != request
            ):
                raise ConflictError("Ключ запроса уже был использован")
            return {**result, "revision": event.revision - 1}
        revision = request.get("revision")
        if type(revision) is not int or revision != plan.revision:
            raise ConflictError("Задача уже изменена. Обновите её и повторите действие.")
        comment = _text(request.get("comment", ""), required=operation in TASK_REASON_REQUIRED or operation == "comment")
        mention = request.get("mention_assignee", False)
        if not isinstance(mention, bool) or (mention and operation != "comment"):
            raise DomainValidationError("Исполнителя можно упомянуть только в комментарии")
        if mention and (not manager or not item.assignment or not self.is_current_member(item.assignment.performer_id)):
            raise AuthorizationError("Упомянуть назначенного сотрудника может руководитель отдела")
        events = []

        def record(updated, kind, *, terminal=True, action=None):
            payload = updated.to_dict()
            payload["command"] = {"operation": kind, "arguments": {"item_id": item_id}}
            if terminal:
                payload.update(
                    department_command=dict(request), department_action=action or operation, department_comment=comment
                )
                if mention:
                    payload["department_mentioned_performer_id"] = item.assignment.performer_id
            assignment = updated.item(item_id).assignment
            events.append(
                EventEnvelope.create(
                    stream_id=stream,
                    project_id=updated.project_id,
                    revision=updated.revision + 1,
                    event_type=f"work_plan.{kind}",
                    payload=payload,
                    actor=ActorSnapshot.from_principal(actor),
                    recorded_at=at,
                    idempotency_key=key if terminal else None,
                    performer_id=assignment.performer_id if assignment else None,
                )
            )

        if operation == "comment":
            plan = plan.record_comment(item_id, expected_revision=plan.revision, at=at)
            record(plan, "record_comment")
        elif operation in {"archive", "restore"}:
            plan = plan.set_item_archive(
                item_id, archived=operation == "archive", expected_revision=plan.revision, at=at,
            )
            record(plan, "set_item_archive")
        elif operation == "log_time":
            hours = _hours(request.get("hours"))
            if not hours:
                raise DomainValidationError("Укажите количество часов больше нуля")
            if item.state is not WorkItemState.RUNNING:
                raise DomainValidationError("Время можно записать для задачи в работе")
            plan = plan.record_progress(
                item_id,
                item.progress.fraction,
                item.progress.actual_effort_hours + hours,
                expected_revision=plan.revision,
                at=at,
            )
            record(plan, "record_progress")
        elif operation == "schedule":
            if request.get("performer_id") != (performer.id if performer else None):
                raise DomainValidationError("Исполнитель задачи не найден")
            if performer and (not performer.active or not self.is_current_member(performer.id)):
                raise DomainValidationError("Исполнитель должен входить в отдел")
            assignment = WorkAssignment(performer.id, performer.principal_id) if performer else None
            estimate = WorkEstimate(
                effort_hours=_hours(request.get("estimated_hours", item.estimate.effort_hours)),
                planned_start=_date(request["planned_start"])
                if "planned_start" in request
                else item.estimate.planned_start,
                planned_finish=_date(request["planned_finish"])
                if "planned_finish" in request
                else item.estimate.planned_finish,
                response_due_at=_date(request["response_due_at"])
                if "response_due_at" in request
                else item.estimate.response_due_at,
            )
            priority = _priority(request["priority"]) if "priority" in request else None
            plan = plan.redistribute(item_id, assignment, estimate, expected_revision=plan.revision, at=at, priority=priority)
            record(plan, "redistribute")
        elif operation == "link":
            WorkPlanningService.validate_execution_reference(plan, item_id, order=order, job=job)
            plan = plan.link_execution(
                item_id,
                work_order_id=order.id if order else None,
                plugin_job_id=job.id if job else None,
                expected_revision=plan.revision,
                at=at,
            )
            record(plan, "link_execution")
        else:
            if not item.assignment and operation != "cancel":
                raise DomainValidationError("Сначала назначьте исполнителя")
            if operation == "return" and item.state is not WorkItemState.IN_REVIEW:
                raise DomainValidationError("На доработку можно вернуть только сданную задачу")
            if operation == "reopen" and item.state is not WorkItemState.ACCEPTED:
                raise DomainValidationError("Повторно открыть можно только принятую задачу")
            if operation == "start" and item.state not in {WorkItemState.PLANNED, WorkItemState.BLOCKED}:
                raise DomainValidationError("Начать можно только запланированную или заблокированную задачу")
            if operation == "accept" and validate_acceptance is not None:
                validate_acceptance(plan, item)
            if operation == "submit":
                if item.state is not WorkItemState.RUNNING:
                    raise DomainValidationError("Сдать можно только задачу в работе")
                hours = _hours(
                    request.get("hours", item.progress.actual_effort_hours),
                    maximum=max(1_000_000, item.progress.actual_effort_hours),
                )
                plan = plan.record_progress(item_id, 1, hours, expected_revision=plan.revision, at=at)
                record(plan, "record_progress", terminal=False)
            if operation == "cancel" and plan.state is WorkPlanState.DRAFT:
                raise DomainValidationError("Активируйте план проекта перед изменением статуса")
            plan = plan.move_item(
                item_id,
                _STATES[operation],
                reason=comment or None,
                expected_revision=plan.revision,
                at=at,
            )
            self_close = (
                operation == "submit"
                and plan.project_id == self.scope_id
                and any(
                    event.payload.get("command", {}).get("arguments", {}).get("item_id") == item_id
                    and event.payload.get("department_request", {}).get("review_required") is False
                    for event in self.events.load_stream(stream, event_types=("work_plan.add_item",))
                )
            )
            record(plan, "move_item", terminal=not self_close)
            if self_close:
                plan = plan.move_item(item_id, WorkItemState.ACCEPTED, expected_revision=plan.revision, at=at)
                record(plan, "move_item", action="complete")
        self.events.append(stream, expected_revision=revision + 1, events=events)
        return {**result, "revision": plan.revision}

    @staticmethod
    def validate_period(start: datetime, end: datetime) -> None:
        if end < start or end - start > timedelta(days=62):
            raise DomainValidationError("Выберите период не длиннее 62 дней")

    def timeline(
        self,
        performers: Iterable[Performer],
        project_items: Iterable[tuple[str, str, dict]],
        *,
        start: datetime,
        end: datetime,
        now: datetime,
    ) -> dict:
        self.validate_period(start, end)
        periods = self._periods()
        people = sorted(performers, key=lambda person: (person.name.casefold(), person.id))
        members = [p for p in people if p.active and self._current(periods, p.id)]
        included = {
            person.id
            for person in people
            if any(joined <= end and (left is None or left > start) for joined, left in periods.get(person.id, ()))
        }
        report = WorkPlanAnalytics.report(
            self.events.load_stream(f"work-plan:{_PLAN_ID}"),
            project_id=self.scope_id,
            as_of=now,
            assume_sorted=True,
        )

        def member_at(performer_id, at):
            return any(joined <= at and (left is None or at < left) for joined, left in periods.get(performer_id, ()))

        tasks = []
        queue = []
        for project_id, project_name, item in chain(
            project_items,
            ((None, "Задачи отдела", item) for item in report["items"]),
        ):
            by_employee = defaultdict(list)
            note = ""
            comments = []
            automation = []
            reported = defaultdict(float)
            backdated_hours = defaultdict(float)
            for change in item["changes"]:
                at = _date(change.get("effective_at") or change["at"])
                if change.get("department_note"):
                    note = change["department_note"]
                if change["operation"] == "record_comment":
                    entry = {
                        "at": change["at"],
                        "actor": change["actor_name"],
                        "text": change["department_comment"],
                    }
                    if change.get("department_mentioned_performer_id"):
                        entry["mentioned_performer_id"] = change["department_mentioned_performer_id"]
                    comments.append(entry)
                    continue
                if change["operation"] == "escalate_overdue":
                    automation.append({
                        "at": change["at"], "actor": change["actor_name"], "reason": change.get("escalation_reason"),
                    })
                    continue
                performer_id = change["performer_id"]
                if not performer_id or not start <= at <= end:
                    continue
                if change.get("department_completed") or change.get("department_setup"):
                    # A manual entry may describe work before the person was
                    # added to the roster. It belongs to the employee who was
                    # a member when the administrator entered it.
                    if not member_at(performer_id, _date(change["at"])):
                        continue
                    included.add(performer_id)
                elif not member_at(performer_id, at):
                    continue
                reported[performer_id] += change["effort_delta"]
                if change.get("department_setup"):
                    backdated_hours[performer_id] += change["effort_delta"]
                    continue
                hours = change["effort_delta"]
                if change.get("department_completed"):
                    hours += backdated_hours.pop(performer_id, 0)
                by_employee[performer_id].append(
                    {
                        "at": at.isoformat(),
                        "recorded_at": change["at"],
                        "actor": change["actor_name"],
                        "action": "manual_completed"
                        if change.get("department_completed")
                        else (change.get("department_action") or change["operation"]),
                        "state": change["state"],
                        "hours": hours,
                        "comment": change.get("department_comment"),
                    }
                )
            assigned = item["performer_id"]
            planned_start, planned_finish = _date(item["planned_start"]), _date(item["planned_finish"])
            planned = planned_start or planned_finish
            planned_end = planned_finish or planned_start
            overlaps = planned is not None and planned <= end and planned_end >= start
            open_work = item["state"] not in {"accepted", "cancelled"}
            last_transition = next(
                (event for event in reversed(item["changes"]) if event["operation"] == "move_item"), {}
            )
            administrative_completion = item["state"] == "in_review" and bool(
                last_transition.get("department_completed")
            )
            base = {
                "item_id": item["item_id"],
                "plan_id": item["plan_id"],
                "revision": item["plan_revision"],
                "title": item["title"],
                "kind": item["kind"],
                "description": item["description"],
                "project_id": project_id,
                "project_name": project_name,
                "state": "recorded_completed" if administrative_completion else item["state"],
                "archived": item["archived"],
                "workflow_state": item["state"],
                "current_performer_id": assigned,
                "estimated_hours": item["planned_effort_hours"],
                "remaining_hours": item["remaining_estimated_hours"],
                "actual_hours": item["reported_effort_hours"],
                "priority": item["priority"],
                "is_leaf": item["is_leaf"],
                "overdue": item["overdue"] and not administrative_completion,
                "response_overdue": item["response_overdue"],
                "response_due_at": item["response_due_at"],
                "note": note,
                "comments": comments,
                "automation": automation,
                "plan_closed": item.get("plan_state") in {"completed", "cancelled"},
                "allowed_state_actions": [
                    action for action, target in _STATES.items() if target.value in item["allowed_transitions"]
                ],
                "actions_requiring_reason": [
                    action for action, target in _STATES.items() if target.value in item["transitions_requiring_reason"]
                ],
                "blocking_reason": item["blocking_reason"],
                "linked": item.get("linked", ()),
                "schedule_start": item["planned_start"],
                "schedule_finish": item["planned_finish"],
            }
            if (not assigned or assigned not in included) and open_work and not administrative_completion:
                queue.append(
                    {
                        **base,
                        "performer_id": assigned,
                        "planned_start": item["planned_start"],
                        "planned_finish": item["planned_finish"],
                        "reported_hours": 0,
                        "events": [],
                    }
                )
            if assigned in included and (overlaps or (open_work and not administrative_completion and end >= now)):
                by_employee.setdefault(assigned, [])
            for performer_id, history in by_employee.items():
                tasks.append(
                    {
                        **base,
                        "performer_id": performer_id,
                        "planned_start": item["planned_start"] if performer_id == assigned else None,
                        "planned_finish": item["planned_finish"] if performer_id == assigned else None,
                        "reported_hours": reported[performer_id],
                        "events": history,
                    }
                )

        capacities = self.capacities()

        def entry(person):
            return {
                "id": person.id,
                "name": person.name,
                "active": person.active,
                "capacity_hours": capacities.get(person.id),
            }

        return {
            "employees": [entry(p) for p in people if p.id in included],
            "members": [entry(p) for p in members],
            "candidates": [entry(p) for p in people if p.active and not self._current(periods, p.id)],
            "tasks": tasks,
            "queue": queue,
        }
