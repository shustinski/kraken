"""Authorize the narrowly scoped issuance of frames already recorded in a plan."""

from __future__ import annotations

from dataclasses import dataclass

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.errors import AuthorizationError, ConflictError, NotFoundError
from kraken_manager.application.planning import WorkPlanningService
from kraken_manager.application.ports import EventStore, PerformerStore, StorageProfile, UnitOfWork
from kraken_manager.application.use_cases import _layer_stream
from kraken_manager.application.work_plan_transfer import WorkPlanTransferService
from kraken_manager.domain.common import DomainValidationError, PerformerId
from kraken_manager.domain.identity import Permission, Principal
from kraken_manager.domain.planning import WorkItem, WorkItemState, WorkPlan, WorkPlanState
from kraken_manager.domain.project import Project, ProjectState
from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.work_orders import WorkKind, WorkOrder
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.domain.workflows import ReviewBatch


@dataclass(frozen=True, slots=True)
class PlannedWorkIssue:
    reference: WorkReference
    layer_id: str
    kind: WorkKind
    assignee_id: str
    coordinates: tuple[tuple[int, int], ...]

    def validate_selection(
        self, *, layer_id: str, kind: WorkKind, assignee_id: str, selection: FrameSelectionV1
    ) -> None:
        if (
            self.layer_id != layer_id
            or self.kind != kind
            or self.assignee_id != assignee_id
            or selection.cardinality() != len(self.coordinates)
            or set(self.coordinates) != {(c.x, c.y) for c in selection.iter_coordinates()}
        ):
            raise DomainValidationError("Выдаваемое задание не соответствует выбранной работе по кадрам")


def authorize_planned_issue(
    unit: UnitOfWork,
    project: Project,
    scope: PlannedWorkIssue,
    *,
    principal: Principal,
    storage: StorageProfile,
    gitlab_identity_verified: bool = False,
    performers: PerformerStore | None = None,
    idempotency_key: str | None = None,
) -> tuple[WorkPlan, WorkItem]:
    if project is None or scope.reference.project_id != project.id:
        raise NotFoundError("Карточка не относится к выбранному проекту")
    if project.state != ProjectState.ACTIVE:
        raise ConflictError("Проект находится в архиве")
    plan, item = WorkPlanTransferService.resolve(
        unit.event_store,
        project.id,
        scope.reference.plan_id,
        scope.reference.item_id,
    )
    decision = AuthorizationPolicy().decide(
        principal=principal,
        storage=storage,
        permission=Permission.ASSIGN_WORK,
        roles=unit.acl.roles_for(project.id, principal.id),
        gitlab_identity_verified=gitlab_identity_verified,
    )
    if not decision.allowed:
        if decision.code != "project_permission_missing":
            decision.require()
        eligible = (
            performers.get(PerformerId(role.performer_id))
            for role in (item.assignment, item.responsible)
            if role is not None and performers is not None
        )
        if not any(person and person.active and person.principal_id == principal.id for person in eligible):
            raise AuthorizationError("Выдать кадры может исполнитель или ответственный за работу")
    if item.work_order_ids:
        existing = unit.projections.get_work_order(item.work_order_ids[0])
        if (
            len(item.work_order_ids) != 1
            or existing is None
            or not idempotency_key
            or existing.idempotency_key != idempotency_key
            or existing.created_by != principal.id
        ):
            raise ConflictError("Кадры из этой карточки уже выданы")
    if (
        plan.deleted
        or item.archived
        or item.state not in {WorkItemState.PLANNED, WorkItemState.RUNNING}
        or plan.state in {WorkPlanState.COMPLETED, WorkPlanState.CANCELLED}
    ):
        raise ConflictError("Выдача кадров из закрытой или архивной работы недоступна")
    if (
        scope.kind not in {WorkKind.STITCH, WorkKind.VECTORIZE, WorkKind.VECTOR_REVIEW}
        or item.scope.layer_ids != (scope.layer_id,)
        or not item.scope.frame_ids
        or len(scope.coordinates) != len(item.scope.frame_ids)
        or {project.frame_id_at(x, y) for x, y in scope.coordinates} != set(item.scope.frame_ids)
    ):
        raise DomainValidationError("Выберите слой и точный набор кадров из карточки работы")
    return plan, item


def link_issued_order(
    events: EventStore, plan: WorkPlan, item: WorkItem, order: WorkOrder, principal: Principal
) -> None:
    changed = plan.link_execution(item.id, work_order_id=order.id, expected_revision=plan.revision)
    planning = WorkPlanningService(events)
    command = planning._command("link_execution", {"item_id": item.id, "work_order_id": order.id})
    event = planning._event(changed, principal, "work_plan.link_execution", command=command)
    events.append(event.stream_id, expected_revision=plan.revision + 1, events=(event,))


def require_planned_batch(unit: UnitOfWork, scope: PlannedWorkIssue, batch: ReviewBatch, principal: Principal) -> None:
    scope.validate_selection(
        layer_id=batch.layer_id, kind=WorkKind.VECTOR_REVIEW, assignee_id=batch.assignee_id, selection=batch.selection
    )
    events = unit.event_store.load_stream(
        _layer_stream(str(batch.layer_id)),
        event_types=("ReviewBatchCreated",),
        payload_match=("review_batch_id", str(batch.id)),
        latest_only=True,
    )
    if (
        not events
        or events[0].payload.get("work_reference") != str(scope.reference)
        or events[0].actor.principal_id != principal.id
    ):
        raise AuthorizationError("Пакет проверки не относится к выдаче из этой карточки")
