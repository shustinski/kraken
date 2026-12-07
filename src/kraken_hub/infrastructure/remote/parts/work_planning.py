"""Hub client for durable engineering plans."""

from __future__ import annotations

from urllib.parse import urlencode

from kraken_manager.domain.planning import WorkPlan
from kraken_manager.domain.work_reference import WorkReference


def _plan(payload):
    return WorkPlan.from_dict({"schema_version": 1, "plan": payload})


class WorkPlanningMixin:
    def supports_shared_work_views(self, project_id):
        return bool(project_id)

    def list_shared_work_views(self, project_id):
        return self._call("GET", f"/api/v1/projects/{project_id}/work-views")

    def save_shared_work_view(self, project_id, view_id, payload, *, expected_revision, idempotency_key):
        return self._call(
            "PUT", f"/api/v1/projects/{project_id}/work-views/{view_id}",
            payload=payload, if_match=expected_revision, idempotency_key=idempotency_key,
        )

    def delete_shared_work_view(self, project_id, view_id, *, expected_revision, idempotency_key):
        return self._call(
            "DELETE", f"/api/v1/projects/{project_id}/work-views/{view_id}",
            if_match=expected_revision, idempotency_key=idempotency_key,
        )

    def department_timeline(self, start, end):
        query = urlencode({"start": start.isoformat(), "end": end.isoformat()})
        return self._call("GET", f"/api/v1/department/timeline?{query}")

    def department_set_member(self, performer_id, included):
        self._call("PUT", f"/api/v1/department/members/{performer_id}", payload={"included": included})

    def department_add_task(self, payload, *, idempotency_key):
        return self._call("POST", "/api/v1/department/tasks", payload=payload, idempotency_key=idempotency_key)

    def department_task_command(self, payload, *, idempotency_key):
        return self._call("POST", "/api/v1/department/tasks/commands", payload=payload, idempotency_key=idempotency_key)

    def department_my_tasks(self):
        return self._call("GET", "/api/v1/department/my-tasks")["tasks"]

    def department_profile_activity(self):
        return self._call("GET", "/api/v1/department/profile-activity")

    def department_get_task(self, item_id):
        return self._call("GET", f"/api/v1/department/tasks/{item_id}")

    def department_bulk_assign(self, payload, *, idempotency_key):
        return self._call("POST", "/api/v1/department/tasks/bulk-assign", payload=payload, idempotency_key=idempotency_key)

    def department_preview_overdue(self):
        return self._call("GET", "/api/v1/department/automation/overdue")

    def department_escalate_overdue(self, preview, *, idempotency_key):
        return self._call(
            "POST", "/api/v1/department/automation/overdue",
            payload={key: preview[key] for key in ("revision", "as_of")},
            idempotency_key=idempotency_key,
        )

    def department_set_overdue_automatic(self, enabled):
        self._call("PUT", "/api/v1/department/automation/overdue/policy", payload={"enabled": enabled})

    def department_set_capacity(self, performer_id, hours):
        self._call("PUT", f"/api/v1/department/members/{performer_id}/capacity", payload={"hours": hours})

    def department_execution_choices(self, project_id):
        return self._call("GET", f"/api/v1/department/projects/{project_id}/execution-choices")

    def work_plan_choices(self, project_id):
        payload = self._call("GET", f"/api/v1/projects/{project_id}/work-plan-choices")
        return tuple((identifier, title) for identifier, title in payload["items"])

    def list_work_plans(self, project_id):
        payload = self._call("GET", f"/api/v1/projects/{project_id}/work-plans")
        return tuple(_plan(item) for item in payload["items"])

    def get_work_plan(self, project_id, plan_id):
        return _plan(self._call("GET", f"/api/v1/projects/{project_id}/work-plans/{plan_id}"))

    def resolve_work_item_reference(self, project_id, plan_id, item_id):
        result = self._call("GET", f"/api/v1/projects/{project_id}/work-plans/{plan_id}/items/{item_id}/reference")
        return WorkReference(**result)

    def transfer_work_item(
        self, *, project_id, source_plan_id, target_plan_id, item_id, principal,
        expected_revision, target_expected_revision, idempotency_key,
    ):
        result = self._call(
            "POST", f"/api/v1/projects/{project_id}/work-plans/{source_plan_id}/items/{item_id}/transfer",
            payload={"target_plan_id": target_plan_id, "target_expected_revision": target_expected_revision},
            idempotency_key=idempotency_key, if_match=expected_revision,
        )
        return _plan(result["source"]), _plan(result["target"])

    def create_work_plan(self, *, project_id, title, principal, idempotency_key):
        return _plan(
            self._call(
                "POST",
                f"/api/v1/projects/{project_id}/work-plans",
                payload={"title": title},
                idempotency_key=idempotency_key,
            )
        )

    def mutate_work_plan(
        self,
        *,
        project_id,
        plan_id,
        principal,
        expected_revision,
        operation,
        arguments,
        idempotency_key,
    ):
        return _plan(
            self._call(
                "POST",
                f"/api/v1/projects/{project_id}/work-plans/{plan_id}/commands",
                payload={"operation": operation, "arguments": arguments},
                idempotency_key=idempotency_key,
                if_match=expected_revision,
            )
        )

    def list_work_templates(self, project_id):
        from kraken_manager.domain.planning_templates import WorkPlanTemplate

        payload = self._call("GET", f"/api/v1/projects/{project_id}/work-plan-templates")
        return tuple(WorkPlanTemplate.from_dict({"schema_version": 1, "template": item}) for item in payload["items"])

    def get_work_template(self, project_id, template_id, *, version=None):
        from kraken_manager.domain.planning_templates import WorkPlanTemplate

        suffix = "" if version is None else f"?version={int(version)}"
        payload = self._call("GET", f"/api/v1/projects/{project_id}/work-plan-templates/{template_id}{suffix}")
        return WorkPlanTemplate.from_dict({"schema_version": 1, "template": payload})

    def save_work_template(
        self, *, project_id, principal, definition, idempotency_key, template_id=None, expected_version=0
    ):
        from kraken_manager.domain.planning_templates import WorkPlanTemplate

        base = f"/api/v1/projects/{project_id}/work-plan-templates"
        payload = self._call(
            "POST" if template_id is None else "PUT",
            base if template_id is None else f"{base}/{template_id}",
            payload=definition,
            idempotency_key=idempotency_key,
            if_match=expected_version,
        )
        return WorkPlanTemplate.from_dict({"schema_version": 1, "template": payload})

    def work_plan_analytics(self, project_id, *, principal, **request):
        from datetime import datetime
        payload = {key: value.isoformat() if isinstance(value, datetime) else value for key, value in request.items()}
        return self._call("POST", f"/api/v1/projects/{project_id}/work-planning/analytics", payload=payload)
