"""Persist performer work with the same transaction and event log as artifacts."""

from __future__ import annotations

from collections.abc import Callable

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.errors import AuthorizationError, ConcurrencyError, NotFoundError
from kraken_manager.application.planned_work_issue import (
    PlannedWorkIssue, authorize_planned_issue, link_issued_order, require_planned_batch,
)
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope, ProgramSnapshot
from kraken_manager.domain.identity import Permission
from kraken_manager.domain.work_orders import WorkKind, WorkOrder


def record_work_order(
    *, uow_factory, profiles, principal, project_id, idempotency_key: str,
    operation: str, command: object, change: Callable[[object], WorkOrder], encode: Callable, decode: Callable,
    gitlab_identity_verified: bool = False, planned_issue: PlannedWorkIssue | None = None, performers=None,
    stage_related_job: Callable | None = None,
) -> WorkOrder:
    """Authorize, deduplicate, append, and project one work-order change.

    ``change`` reads and checks the current aggregate inside the transaction.
    Event-stream compare-and-swap protects PostgreSQL callers; the filesystem
    unit of work additionally holds the project writer lock.
    """
    with uow_factory() as unit:
        project = unit.projections.get_project(project_id)
        if project is None:
            raise NotFoundError("Project was not found")
        storage = profiles.get(project.storage_profile)
        if planned_issue is None:
            cancelled_order = (
                unit.projections.get_work_order(operation.removeprefix("cancel:"))
                if operation.startswith("cancel:") else None
            )
            own_cancellation = cancelled_order is not None and cancelled_order.created_by == principal.id
            if operation.startswith("progress:"):
                progress_order = unit.projections.get_work_order(operation.removeprefix("progress:"))
                performer = performers.get(progress_order.assignee_id) if performers and progress_order else None
                if performer is None or performer.principal_id != principal.id:
                    raise AuthorizationError("Only the assigned performer can report checked frames")
            AuthorizationPolicy().require(
                principal=principal, storage=storage,
                permission=(Permission.VIEW_PROJECT
                            if own_cancellation or operation.startswith("progress:") else Permission.ASSIGN_WORK),
                roles=unit.acl.roles_for(project.id, principal.id),
                gitlab_identity_verified=gitlab_identity_verified,
            )
        else:
            plan, item = authorize_planned_issue(
                unit, project, planned_issue, principal=principal, storage=storage,
                gitlab_identity_verified=gitlab_identity_verified, performers=performers, idempotency_key=idempotency_key,
            )
        prior = unit.event_store.find_by_idempotency_key(project.id, idempotency_key)
        if prior:
            event = prior[-1]
            if event.actor.principal_id != principal.id:
                raise ConcurrencyError("Idempotency key belongs to another actor")
            if event.event_type != "WorkOrderRecordedV1" or event.payload.get("operation") != operation:
                raise ConcurrencyError("Idempotency key was already used for another operation")
            # Frozen event JSON uses tuples; compare through the same codec.
            if encode(event.payload.get("command")) != encode(command):
                raise ConcurrencyError("Idempotency key was already used for another command")
            return decode(WorkOrder, event.payload["work_order"])
        order = change(unit.projections)
        if order.project_id != project.id:
            raise ValueError("Work order belongs to another project")
        stream = f"work-order:{order.id}"
        revision = unit.event_store.current_revision(stream)
        current = unit.projections.get_work_order(order.id)
        if current is not None and order.revision != current.revision + 1:
            raise ConcurrencyError("Work order revision changed")
        if current is None and order.revision != 0:
            raise ConcurrencyError("A new work order must start at revision zero")
        if planned_issue is not None:
            if current is not None or order.revision != 0 or order.created_by != principal.id:
                raise ConcurrencyError("Из карточки можно только выдать новое задание")
            planned_issue.validate_selection(layer_id=order.layer_id, kind=order.kind,
                                            assignee_id=order.assignee_id, selection=order.selection)
            if order.kind is WorkKind.VECTOR_REVIEW:
                batch = unit.projections.get_review_batch(order.related_batch_id)
                if batch is None or batch.project_id != project.id:
                    raise NotFoundError("Пакет проверки не найден")
                require_planned_batch(unit, planned_issue, batch, principal)
            link_issued_order(unit.event_store, plan, item, order, principal)
        event = EventEnvelope.create(
            stream_id=stream, project_id=project.id, revision=revision + 1,
            event_type="WorkOrderRecordedV1",
            payload={"operation": operation, "command": encode(command), "work_order": encode(order)},
            actor=ActorSnapshot.from_principal(principal), performer_id=order.assignee_id,
            program=ProgramSnapshot("Kraken"), idempotency_key=idempotency_key,
        )
        unit.event_store.append(stream, expected_revision=revision, events=(event,))
        unit.projections.save_work_order(order)
        if stage_related_job is not None:
            stage_related_job(unit, order)
        unit.commit()
        return order
