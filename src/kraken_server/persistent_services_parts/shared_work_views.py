"""Persistent server adapter for shared work-board views."""

from kraken_manager.application.errors import NotFoundError
from kraken_manager.application.planning import WorkPlanningService
from kraken_manager.domain.common import DomainValidationError, validate_uuid


class SharedWorkViewsMixin:
    def list_shared_work_views(self, project_id, principal_id):
        from kraken_manager.application.shared_work_views import SharedWorkViewsService

        actor = self._actor(principal_id)
        try:
            with self.uow_factory() as unit:
                project = self._planning_project(unit.projections, project_id)
                return SharedWorkViewsService(unit.event_store).list(
                    str(project.id), principal=actor, storage=self.profiles.get(project.storage_profile),
                    roles=unit.acl.roles_for(project.id, actor.id),
                )
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def save_shared_work_view(self, project_id, view_id, payload, context):
        if set(payload) != {"name", "filters"} or not isinstance(payload["filters"], dict):
            from kraken_server.services import ValidationError

            raise ValidationError("Укажите название и фильтры вида")
        return self._mutate_shared_work_view(project_id, view_id, context, payload=payload)

    def delete_shared_work_view(self, project_id, view_id, context):
        return self._mutate_shared_work_view(project_id, view_id, context)

    def _mutate_shared_work_view(self, project_id, view_id, context, *, payload=None):
        from kraken_manager.application.shared_work_views import SharedWorkViewsService

        actor = self._actor(context.actor_id)
        try:
            with self.uow_factory() as unit:
                project = self._planning_project(unit.projections, project_id, mutate=True)
                unit.lock_project_acl(project.id)
                service = SharedWorkViewsService(unit.event_store)
                permissions = {
                    "principal": actor,
                    "storage": self.profiles.get(project.storage_profile),
                    "roles": unit.acl.roles_for(project.id, actor.id),
                    "gitlab_identity_verified": True,
                    "expected_revision": context.expected_revision,
                    "idempotency_key": context.idempotency_key,
                }
                if payload is None:
                    result = service.delete(str(project.id), str(view_id), **permissions)
                else:
                    filters = payload["filters"]
                    if filters.get("plan_ids") is not None:
                        plan_id = validate_uuid(filters["plan_ids"])
                        plan = WorkPlanningService(unit.event_store).load(plan_id)
                        if plan.project_id != project.id:
                            raise NotFoundError("План не относится к выбранному проекту")
                    if filters.get("layer_ids") is not None:
                        layer_id = validate_uuid(filters["layer_ids"])
                        layer = unit.projections.get_layer(layer_id)
                        if layer is None or layer.project_id != project.id:
                            raise DomainValidationError("Слой не относится к выбранному проекту")
                    result = service.save(
                        str(project.id), str(view_id), name=payload["name"], filters=filters, **permissions,
                    )
                unit.commit()
                return result
        except Exception as exc:
            self._translate_planning_error(exc)
            raise
