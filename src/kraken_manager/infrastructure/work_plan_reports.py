"""Authorized collection of versioned planning facts for report generation."""

from __future__ import annotations

from collections.abc import Mapping

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.work_plan_analytics import WorkPlanAnalytics, field, timestamp
from kraken_manager.application.planning import PLAN_EVENT_TYPES
from kraken_manager.domain.common import DomainValidationError, utc_now, validate_uuid
from kraken_manager.domain.identity import Permission

FIELDS = {
    "as_of",
    "start",
    "end",
    "plan_ids",
    "layer_ids",
    "performer_ids",
    "states",
    "capacity_by_performer",
    "baseline_ids",
}


def project_events(events, project_id, *, as_of=None, plan_ids=(), layer_ids=()):
    project_id = validate_uuid(str(project_id))
    cutoff = None if as_of is None else timestamp(as_of)
    plans, layers = tuple(str(value) for value in plan_ids), tuple(str(value) for value in layer_ids)
    for identifier in (*plans, *layers):
        validate_uuid(identifier)
    streams = {f"work-plan:{value}" for value in plans}
    event_types = (*PLAN_EVENT_TYPES, "LayerPipelineWorkflowV1")
    backing = getattr(events, "backing", events)
    yield from backing.iter_planning_events(
        project_id, event_types=event_types, as_of=cutoff, plan_ids=plans, layer_ids=layers,
    )
    for event in getattr(events, "_pending", ()):
        if str(field(event, "project_id")) != project_id or field(event, "event_type") not in event_types:
            continue
        if cutoff is not None and timestamp(field(event, "recorded_at")) > cutoff:
            continue
        if field(event, "event_type") == "LayerPipelineWorkflowV1":
            if layers and str(field(event, "payload", {}).get("workflow", {}).get("layer_id", "")) not in layers:
                continue
        elif streams and str(field(event, "stream_id")) not in streams:
            continue
        yield event


def planning_report(unit, project, *, principal, profile, request, performers=None):
    if not isinstance(request, Mapping) or set(request) - FIELDS:
        raise DomainValidationError("unknown work-plan analytics fields")
    AuthorizationPolicy().require(
        principal=principal,
        storage=profile,
        roles=unit.acl.roles_for(project.id, principal.id),
        permission=Permission.EXPORT_STATISTICS,
    )
    options = dict(request)
    options.setdefault("as_of", utc_now())

    def transfer_history(reference):
        identifier = validate_uuid(reference["plan_id"])
        stream = f"work-plan:{identifier}"
        return [
            event for event in unit.event_store.load_stream(stream)
            if event.project_id == project.id and event.revision <= reference["through_revision"]
        ]

    report = WorkPlanAnalytics.report(
        project_events(unit.event_store, project.id, as_of=options["as_of"],
                       plan_ids=options.get("plan_ids", ()), layer_ids=options.get("layer_ids", ())),
        project_id=project.id, assume_sorted=True, transfer_history=transfer_history, **options
    )
    performer_ids = {
        item[key] for item in report["items"] for key in ("performer_id", "responsible_performer_id") if item.get(key)
    }
    layer_ids = {identifier for item in report["items"] for identifier in item["layer_ids"]}
    layer_ids.update(item["layer_id"] for item in report["compute_workload"])
    report["performer_names"] = (
        {str(p.id): p.name for p in performers.list(include_archived=True, performer_ids=tuple(sorted(performer_ids)))}
        if performers is not None and performer_ids
        else {}
    )
    report["layer_names"] = unit.projections.layer_names(project.id, tuple(sorted(layer_ids)))
    return report
