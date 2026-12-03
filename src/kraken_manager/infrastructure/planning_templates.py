"""Transport definition codec for safe engineering template authoring."""

from __future__ import annotations

from kraken_manager.application.planning_templates import WorkTemplateService
from kraken_manager.domain.planning_templates import (
    TemplateCriterion,
    TemplateDependency,
    TemplateTask,
    WorkPlanTemplate,
)
from kraken_manager.infrastructure.planning_commands import _mapping


def decode_template_definition(definition, *, template_id, project_id, version):
    data = _mapping(definition, {"title", "description", "tasks", "dependencies"}, "template definition")
    tasks = []
    for value in data.get("tasks", ()):
        task = _mapping(
            value,
            {"key", "title", "multiplicity", "parent_key", "effort_hours", "priority", "criteria"},
            "template task",
        )
        task["criteria"] = tuple(
            TemplateCriterion(**_mapping(c, {"description", "required"}, "template criterion"))
            for c in task.get("criteria", ())
        )
        tasks.append(TemplateTask(**task))
    data["tasks"] = tuple(tasks)
    data["dependencies"] = tuple(
        TemplateDependency(**_mapping(d, {"predecessor_key", "successor_key"}, "template dependency"))
        for d in data.get("dependencies", ())
    )
    return WorkPlanTemplate(id=template_id, project_id=str(project_id), version=version, **data)


def list_templates(events, project_id):
    payloads = events.latest_project_payloads(project_id, stream_prefix="work-template:", event_types=(WorkTemplateService.PUBLISHED_EVENT,))
    result = (WorkPlanTemplate.from_dict(payload) for payload in payloads)
    return tuple(sorted((t for t in result if t.project_id == str(project_id)), key=lambda t: (t.title, t.id)))
