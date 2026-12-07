"""Compose the department read and write operations with PostgreSQL units of work."""

from datetime import datetime, timedelta

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.department_work import DEPARTMENT_SCOPE, DepartmentWork
from kraken_manager.application.planning import WorkPlanningService
from kraken_manager.application.quality import QualityService
from kraken_manager.application.work_plan_analytics import WorkPlanAnalytics
from kraken_manager.domain.common import DomainValidationError, PerformerId, as_utc, utc_now, validate_uuid
from kraken_manager.domain.identity import Permission
from kraken_manager.infrastructure.work_plan_reports import project_events
from kraken_server.services import NotFoundError


class DepartmentMixin:
    def department_timeline(self, principal_id: str, start: datetime, end: datetime, *, own=False) -> dict:
        actor = self._actor(principal_id)
        now = utc_now()
        try:
            start, end = as_utc(start), as_utc(end)
            DepartmentWork.validate_period(start, end)
            with self.uow_factory() as unit:
                department = DepartmentWork(unit.event_store)
                performer = self.performer_store.get_by_principal(actor.id) if own else None
                if own and (
                    performer is None or not performer.active or not department.is_current_member(performer.id)
                ):
                    return {"tasks": []}
                projects = self.list_projects_for_principal(principal_id, include_archived=True)
                project_items = []
                if department.has_membership_history():
                    for choice in projects:
                        project = self._planning_project(unit.projections, choice["project_id"])
                        decision = AuthorizationPolicy().decide(
                            principal=actor,
                            storage=self.profiles.get(project.storage_profile),
                            permission=Permission.EXPORT_STATISTICS,
                            roles=unit.acl.roles_for(project.id, actor.id),
                        )
                        if decision.allowed:
                            items = WorkPlanAnalytics.report(
                                project_events(unit.event_store, project.id, as_of=now),
                                project_id=project.id,
                                as_of=now,
                                performer_ids=(performer.id,) if own else (),
                                assume_sorted=True,
                            )["items"]
                            for item in items:
                                if own and item["performer_id"] != performer.id:
                                    continue
                                item["linked"] = _linked(unit.projections, project.id, item)
                                project_items.append((str(project.id), project.name, item))
                report = department.timeline(
                    (performer,) if own else self.performer_store.list(include_archived=True),
                    project_items,
                    start=start,
                    end=end,
                    now=now,
                )
                if own:
                    return {
                        "tasks": [
                            task
                            for task in report["tasks"]
                            if task["performer_id"] == performer.id and task["current_performer_id"] == performer.id
                        ]
                    }
                report["projects"] = [
                    {"id": item["project_id"], "name": item["name"]} for item in projects if item["state"] == "active"
                ]
                return report
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_my_tasks(self, principal_id: str) -> dict:
        now = utc_now()
        return self.department_timeline(principal_id, now - timedelta(days=30), now + timedelta(days=31), own=True)

    def department_profile_activity(self, principal_id: str, *, manager: bool = False) -> dict:
        actor = self._actor(principal_id)
        try:
            with self.uow_factory() as unit:
                return DepartmentWork(unit.event_store).profile_activity(
                    actor=actor, manager=manager, performer=self.performer_store.get_by_principal(actor.id),
                )
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_get_task(self, principal_id: str, item_id: str, *, manager: bool = False) -> dict:
        actor = self._actor(principal_id)
        try:
            with self.uow_factory() as unit:
                return DepartmentWork(unit.event_store).get_task(
                    item_id,
                    actor=actor,
                    manager=manager,
                    at=utc_now(),
                    performer=self.performer_store.get_by_principal(actor.id) if not manager else None,
                )
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_preview_overdue(self) -> dict:
        with self.uow_factory() as unit:
            return DepartmentWork(unit.event_store).preview_overdue(at=utc_now())

    def department_set_overdue_automatic(self, principal_id, enabled) -> None:
        actor = self._actor(principal_id)
        try:
            with self.uow_factory() as unit:
                unit.lock_project_acl(DEPARTMENT_SCOPE)
                DepartmentWork(unit.event_store).set_overdue_automatic(enabled, actor=actor, at=utc_now())
                unit.commit()
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_bulk_assign(self, request, context) -> dict:
        actor = self._actor(context.actor_id)
        try:
            with self.uow_factory() as unit:
                unit.lock_project_acl(DEPARTMENT_SCOPE)
                project_plan = None
                if "project_id" in request:
                    project_id = validate_uuid(request["project_id"])
                    unit.lock_project_acl(project_id)
                    project = self._planning_project(unit.projections, project_id, mutate=True)
                    AuthorizationPolicy().require(
                        principal=actor, storage=self.profiles.get(project.storage_profile),
                        roles=unit.acl.roles_for(project.id, actor.id), permission=Permission.ASSIGN_WORK,
                        gitlab_identity_verified=True,
                    )
                    project_plan = WorkPlanningService(unit.event_store).load(validate_uuid(request["plan_id"]))
                    if project_plan.project_id != project.id:
                        raise NotFoundError("План не относится к выбранному проекту")
                result = DepartmentWork(unit.event_store).bulk_assign(
                    request["item_ids"], performer=self._department_performer(request["performer_id"]),
                    actor=actor, at=utc_now(), revision=request["revision"], key=context.idempotency_key,
                    project_plan=project_plan,
                )
                unit.commit()
                return result
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def run_department_automation(self) -> list[str]:
        with self.uow_factory() as unit:
            unit.lock_project_acl(DEPARTMENT_SCOPE)
            changed = DepartmentWork(unit.event_store).run_overdue_cycle(at=utc_now())
            unit.commit()
            return changed

    def department_escalate_overdue(self, revision, as_of, context) -> dict:
        actor = self._actor(context.actor_id)
        try:
            with self.uow_factory() as unit:
                unit.lock_project_acl(DEPARTMENT_SCOPE)
                result = DepartmentWork(unit.event_store).escalate_overdue(
                    actor=actor, at=utc_now(), revision=revision, key=context.idempotency_key, cutoff=as_of,
                )
                unit.commit()
                return result
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_set_member(self, principal_id: str, performer_id: str, included: bool) -> None:
        actor = self._actor(principal_id)
        try:
            with self.uow_factory() as unit:
                unit.lock_project_acl(DEPARTMENT_SCOPE)
                performer = self.performer_store.get(PerformerId(validate_uuid(performer_id)))
                if performer is None or (included and not performer.active):
                    raise NotFoundError("Исполнитель недоступен")
                DepartmentWork(unit.event_store).set_member(performer.id, included, actor=actor, at=utc_now())
                unit.commit()
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_add_task(self, request, context) -> dict:
        actor = self._actor(context.actor_id)
        try:
            with self.uow_factory() as unit:
                unit.lock_project_acl(DEPARTMENT_SCOPE)
                performer = self._department_performer(request.get("performer_id"))
                project_id, plan_id = request.get("project_id"), request.get("plan_id")
                plan = None
                if project_id is not None:
                    project_id = validate_uuid(project_id)
                    unit.lock_project_acl(project_id)
                    project = self._planning_project(unit.projections, project_id, mutate=True)
                    AuthorizationPolicy().require(
                        principal=actor,
                        permission=Permission.ASSIGN_WORK,
                        storage=self.profiles.get(project.storage_profile),
                        roles=unit.acl.roles_for(project.id, actor.id),
                        gitlab_identity_verified=True,
                    )
                    plan = WorkPlanningService(unit.event_store).load(validate_uuid(plan_id))
                    if plan.project_id != project.id:
                        raise NotFoundError("План не относится к выбранному проекту")
                elif plan_id is not None:
                    raise DomainValidationError("Для задачи отдела план выбирается автоматически")
                result = DepartmentWork(unit.event_store).add_task(
                    request,
                    performer,
                    actor=actor,
                    at=utc_now(),
                    key=context.idempotency_key,
                    project_plan=plan,
                )
                unit.commit()
                return result
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def _department_performer(self, identifier):
        if identifier is None:
            return None
        performer = self.performer_store.get(PerformerId(validate_uuid(identifier)))
        if performer is None:
            raise NotFoundError("Исполнитель не найден")
        return performer

    def department_set_capacity(self, principal_id, performer_id, hours):
        actor = self._actor(principal_id)
        try:
            with self.uow_factory() as unit:
                unit.lock_project_acl(DEPARTMENT_SCOPE)
                performer = self._department_performer(performer_id)
                if performer is None or not performer.active:
                    raise NotFoundError("Исполнитель недоступен")
                DepartmentWork(unit.event_store).set_capacity(performer.id, hours, actor=actor, at=utc_now())
                unit.commit()
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_task_command(self, request, context, *, manager):
        actor = self._actor(context.actor_id)
        try:
            with self.uow_factory() as unit:
                unit.lock_project_acl(DEPARTMENT_SCOPE)
                operation = request.get("operation")
                project_id = request.get("project_id")
                plan = None
                order = job = None
                if project_id is not None:
                    project_id = validate_uuid(project_id)
                    unit.lock_project_acl(project_id)
                    project = self._planning_project(unit.projections, project_id, mutate=True)
                    roles = unit.acl.roles_for(project.id, actor.id)
                    if not roles:
                        from kraken_manager.application.errors import AuthorizationError

                        raise AuthorizationError("Нет доступа к выбранному проекту")
                    if manager:
                        AuthorizationPolicy().require(
                            principal=actor,
                            storage=self.profiles.get(project.storage_profile),
                            roles=roles,
                            permission=Permission.ACCEPT_REVIEW
                            if operation in {"accept", "return", "reopen"}
                            else Permission.ASSIGN_WORK,
                            gitlab_identity_verified=True,
                        )
                    plan = WorkPlanningService(unit.event_store).load(validate_uuid(request.get("plan_id")))
                    if plan.project_id != project.id:
                        raise NotFoundError("План не относится к выбранному проекту")
                    if operation == "link":
                        order_id, job_id = request.get("work_order_id"), request.get("plugin_job_id")
                        order = unit.projections.get_work_order(validate_uuid(order_id)) if order_id else None
                        job = unit.projections.get_plugin_job(validate_uuid(job_id)) if job_id else None

                def clear_quality(plan, item):
                    if project_id is not None:
                        evidence = tuple(v for criterion in item.criteria for v in criterion.evidence_version_ids)
                        QualityService.require_clear_inputs(
                            unit.event_store,
                            plan.project_id,
                            evidence,
                            scope=item.scope,
                            projections=unit.projections,
                        )

                result = DepartmentWork(unit.event_store).command(
                    request,
                    actor=actor,
                    manager=manager,
                    at=utc_now(),
                    key=context.idempotency_key,
                    project_plan=plan,
                    performer=self._department_performer(request.get("performer_id"))
                    if operation == "schedule" and manager
                    else None,
                    order=order,
                    job=job,
                    validate_acceptance=clear_quality,
                )
                unit.commit()
                return result
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def department_execution_choices(self, project_id, principal_id):
        self._actor(principal_id)
        project = self._planning_project(self.projections, project_id)
        return {
            "orders": [
                {
                    "id": order.id,
                    "assignee_id": order.assignee_id,
                    "layer_id": order.layer_id,
                    "label": order.instructions or f"Задание · {order.created_at:%d.%m.%Y %H:%M}",
                }
                for order in self.projections.list_work_orders(project.id)
            ],
            "jobs": [
                {
                    "id": job.id,
                    "layer_id": job.layer_id,
                    "label": f"{job.created_at:%d.%m.%Y %H:%M}",
                    "capability": job.capability,
                }
                for job in self.projections.list_plugin_jobs(project.id)
            ],
        }


def _linked(projections, project_id, item):
    linked = []
    job_ids = set(item["plugin_job_ids"])
    for order_id in item["work_order_ids"]:
        order = projections.get_work_order(order_id)
        if order is None or order.project_id != project_id:
            continue
        linked.append({"kind": "order", "state": order.state.value, "at": order.updated_at.isoformat()})
        if order.related_job_id:
            job_ids.add(order.related_job_id)
        if order.related_batch_id:
            batch = projections.get_review_batch(order.related_batch_id)
            if batch is not None and batch.project_id == project_id:
                linked.append({"kind": "review", "state": batch.state.value, "at": batch.updated_at.isoformat()})
    for job_id in sorted(job_ids):
        job = projections.get_plugin_job(job_id)
        if job is not None and job.project_id == project_id:
            linked.append(
                {"kind": "job", "state": job.state.value, "at": (job.finished_at or job.updated_at).isoformat()}
            )
    return linked
