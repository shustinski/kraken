"""Transfer a task through the caller's existing project transaction."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.errors import ConcurrencyError, ConflictError, NotFoundError
from kraken_manager.application.planning import WorkPlanningService
from kraken_manager.application.ports import EventStore, StorageProfile, UnitOfWork
from kraken_manager.domain.common import DomainValidationError, require_non_empty, validate_uuid
from kraken_manager.domain.identity import Permission, Principal, ProjectRole
from kraken_manager.domain.planning import PlanRevisionConflict, WorkItem, WorkPlan


class WorkPlanTransferService:
    """Stage both writes in one UOW; its owner commits or rolls back together."""

    def __init__(self, unit: UnitOfWork, authorization: AuthorizationPolicy | None = None) -> None:
        self.unit = unit
        self.planning = WorkPlanningService(unit.event_store, authorization)

    def transfer(
        self,
        source_plan_id: str,
        target_plan_id: str,
        item_id: str,
        *,
        project_id: str,
        expected_revision: int,
        target_expected_revision: int,
        principal: Principal,
        storage: StorageProfile,
        idempotency_key: str,
        roles: tuple[ProjectRole, ...] = (),
        gitlab_identity_verified: bool = False,
        at: datetime | None = None,
    ) -> tuple[WorkPlan, WorkPlan]:
        self.planning.authorization.require(
            principal=principal,
            storage=storage,
            permission=Permission.ASSIGN_WORK,
            roles=roles,
            gitlab_identity_verified=gitlab_identity_verified,
        )
        project_id = validate_uuid(project_id)
        source_plan_id = validate_uuid(source_plan_id)
        target_plan_id = validate_uuid(target_plan_id)
        item_id = validate_uuid(item_id)
        require_non_empty(idempotency_key, field="idempotency_key")
        for revision in (expected_revision, target_expected_revision):
            if type(revision) is not int or revision < 0:
                raise DomainValidationError("expected revisions must be nonnegative integers")
        signature = self.planning._command(
            "transfer_item",
            {
                "source_plan_id": source_plan_id,
                "target_plan_id": target_plan_id,
                "item_id": item_id,
                "expected_revision": expected_revision,
                "target_expected_revision": target_expected_revision,
            },
        )
        source = self.planning.load(source_plan_id)
        target = self.planning.load(target_plan_id)
        if source.project_id != project_id or target.project_id != project_id:
            raise NotFoundError("Plans do not belong to the project")
        replay = self.unit.event_store.find_by_idempotency_key(project_id, idempotency_key)
        if replay:
            event = replay[0]
            if (
                len(replay) != 1
                or event.stream_id != self.planning.stream_id(source_plan_id)
                or event.event_type != "work_plan.transfer_out"
                or event.payload.get("command") != signature
            ):
                raise ConflictError("Idempotency key belongs to a different plan command")
            return WorkPlan.from_dict(event.payload), WorkPlan.from_dict(event.payload["transfer_target"])
        try:
            changed_source, changed_target = source.transfer_item(
                item_id,
                target,
                expected_revision=expected_revision,
                target_expected_revision=target_expected_revision,
                at=at,
            )
        except PlanRevisionConflict as exc:
            raise ConcurrencyError(str(exc)) from exc
        outgoing = self.planning._event(
            changed_source,
            principal,
            "work_plan.transfer_out",
            idempotency_key,
            signature,
        )
        # Only one event claims the project-wide command key. Its paired result
        # is retained for exact replay even after either plan changes again.
        outgoing = replace(outgoing, payload={**outgoing.payload, "transfer_target": changed_target.to_dict()})
        incoming = self.planning._event(changed_target, principal, "work_plan.transfer_in", command=signature)
        incoming = replace(
            incoming,
            payload={
                **incoming.payload,
                "transfer_source": {"plan_id": source.id, "item_id": item_id, "through_revision": source.revision + 1},
            },
        )
        # Consistent stream lock ordering prevents opposite transfers from
        # acquiring PostgreSQL row locks in opposite orders.
        for event in sorted((outgoing, incoming), key=lambda envelope: envelope.stream_id):
            self.unit.event_store.append(event.stream_id, expected_revision=event.revision - 1, events=(event,))
        return changed_source, changed_target

    @staticmethod
    def resolve(events: EventStore, project_id: str, plan_id: str, item_id: str) -> tuple[WorkPlan, WorkItem]:
        """Resolve an original task link through persistent same-project redirects."""
        project_id = validate_uuid(project_id)
        item_id = validate_uuid(item_id)
        service = WorkPlanningService(events)
        visited: set[str] = set()
        while plan_id not in visited:
            visited.add(plan_id)
            plan = service.load(plan_id)
            if plan.project_id != project_id:
                raise NotFoundError("Plan does not belong to the project")
            item = next((item for item in plan.items if item.id == item_id), None)
            if item is not None:
                return plan, item
            redirect = next((entry for entry in plan.item_redirects if entry.item_id == item_id), None)
            if redirect is None:
                raise NotFoundError("Work item does not belong to this plan")
            plan_id = redirect.target_plan_id
        raise DomainValidationError("Work item redirect contains a cycle")
