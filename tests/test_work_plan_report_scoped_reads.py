"""Report inputs keep full selected histories while excluding unrelated payloads."""

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from kraken_manager.application.work_plan_analytics import WorkPlanAnalytics, field
from kraken_manager.domain.common import DomainValidationError
from kraken_manager.domain.planning import WorkPlan
from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore
from kraken_manager.infrastructure.filesystem.unit_of_work import _StagedEventStore
from kraken_manager.infrastructure.work_plan_reports import project_events
from tests.test_quality_scoped_reads import store as store
from tests.test_work_plan_analytics import BASE, populated


def _event(store, plan_id, revision=1, *, at=BASE, layer_id=None):
    event = store.envelope(store.issue())
    return (
        replace(
            event,
            stream_id=f"work-plan:{plan_id}",
            revision=revision,
            recorded_at=at,
            event_type="work_plan.created",
            payload={},
        )
        if layer_id is None
        else replace(
            event,
            stream_id=f"layer-pipeline:{layer_id}",
            revision=revision,
            recorded_at=at,
            event_type="LayerPipelineWorkflowV1",
            payload={"workflow": {"layer_id": layer_id}},
        )
    )


def test_scope_and_cutoff_apply_before_deserialization_and_keep_append_order(store, monkeypatch):
    plan, other_plan, layer, other_layer = (str(uuid4()) for _ in range(4))
    selected = [
        _event(store, plan),
        _event(store, plan, layer_id=layer),
        _event(store, plan, 2, at=BASE + timedelta(hours=1)),
    ]
    all_events = [
        selected[0],
        _event(store, other_plan),
        selected[1],
        _event(store, plan, layer_id=other_layer),
        selected[2],
        _event(store, plan, 3, at=BASE + timedelta(days=1)),
    ]
    for event in all_events:
        store.append(event)
    copied = []
    if isinstance(store.events, FilesystemEventStore):
        import kraken_manager.infrastructure.filesystem.event_store as module

        original = module.copy.deepcopy

        def copy(value):
            copied.append(value["event_id"])
            return original(value)

        monkeypatch.setattr(module.copy, "deepcopy", copy)
    result = tuple(
        project_events(
            store.events,
            store.project_id,
            plan_ids=(plan,),
            layer_ids=(layer,),
            as_of=(BASE + timedelta(hours=2)).isoformat(),
        )
    )
    assert [field(event, "event_id") for event in result] == [event.event_id for event in selected]
    assert (copied if isinstance(store.events, FilesystemEventStore) else store.decoded) == (
        [event.event_id for event in selected] if copied else [event.stream_id for event in selected]
    )
    assert tuple(project_events(store.events, str(uuid4()))) == ()
    # Plan filters do not suppress independent pipeline workload, and layer
    # filters do not discard plan-wide baselines/dependency histories.
    assert [
        field(event, "event_id")
        for event in project_events(
            store.events,
            store.project_id,
            plan_ids=(str(uuid4()),),
        )
    ] == [selected[1].event_id, all_events[3].event_id]
    assert [
        field(event, "event_id")
        for event in project_events(
            store.events,
            store.project_id,
            layer_ids=(str(uuid4()),),
        )
    ] == [all_events[index].event_id for index in (0, 1, 4, 5)]


def test_layer_only_report_keeps_other_plans_and_preperiod_facts(store):
    history, first, _second, _performer1, _performer2 = populated()
    events = []
    for original in history.events:
        plan = replace(WorkPlan.from_dict(original.payload), project_id=store.project_id)
        event = replace(original, project_id=store.project_id, payload=plan.to_dict(), event_type="work_plan.move_item")
        store.append(event)
        events.append(event)
    other = WorkPlan.create(store.project_id, "No matching layer", at=BASE)
    event = replace(_event(store, other.id), payload=other.to_dict())
    store.append(event)
    events.append(event)
    options = dict(
        project_id=store.project_id,
        as_of=BASE + timedelta(hours=15),
        start=BASE + timedelta(hours=12),
        layer_ids=first.scope.layer_ids,
    )
    expected = WorkPlanAnalytics.report(events, assume_sorted=True, **options)
    actual = WorkPlanAnalytics.report(
        project_events(
            store.events,
            store.project_id,
            as_of=options["as_of"],
            layer_ids=options["layer_ids"],
        ),
        assume_sorted=True,
        **options,
    )
    assert actual == expected
    assert actual["summary"]["plan_count"] == 2
    assert actual["summary"]["mean_lead_hours"] == 11
    assert all(actual["complete_event_history"].values())


@pytest.mark.parametrize("store", ("sqlite", "postgres"), indirect=True)
def test_selected_plan_history_spans_pages_without_per_identifier_queries(store):
    import sqlalchemy as sa

    plan = str(uuid4())
    events = [_event(store, plan, revision, at=BASE + timedelta(seconds=revision)) for revision in range(1, 1003)]
    for event in events:
        store.append(event)
    queries = []

    def before_execute(_connection, _cursor, statement, _parameters, _context, _many):
        if statement.lstrip().startswith("SELECT"):
            queries.append(statement)

    sa.event.listen(store.events.engine, "before_cursor_execute", before_execute)
    try:
        result = tuple(
            project_events(store.events, store.project_id, plan_ids=(plan, *(str(uuid4()) for _ in range(20))))
        )
    finally:
        sa.event.remove(store.events.engine, "before_cursor_execute", before_execute)
    assert [event.event_id for event in result] == [event.event_id for event in events]
    assert len(queries) == 3
    assert len(store.decoded) == 1002


@pytest.mark.parametrize("store", ("filesystem",), indirect=True)
def test_pending_report_events_use_the_same_scope_and_cutoff(store):
    plan, other = str(uuid4()), str(uuid4())
    first = _event(store, plan)
    store.append(first)
    staged = _StagedEventStore(store.events)
    pending = _event(store, plan, 2, at=BASE + timedelta(hours=1))
    unrelated = _event(store, other)
    future = _event(store, plan, 3, at=BASE + timedelta(days=1))
    staged.append(first.stream_id, expected_revision=1, events=(pending, future))
    staged.append(unrelated.stream_id, expected_revision=0, events=(unrelated,))
    result = tuple(project_events(staged, store.project_id, plan_ids=(plan,), as_of=BASE + timedelta(hours=2)))
    assert [field(event, "event_id") for event in result] == [first.event_id, pending.event_id]


def test_empty_scopes_mean_all_plans_and_layers(store):
    events = [_event(store, str(uuid4())), _event(store, str(uuid4()), layer_id=str(uuid4()))]
    for event in events:
        store.append(event)
    assert [
        field(event, "event_id")
        for event in project_events(
            store.events,
            store.project_id,
            plan_ids=[],
            layer_ids=[],
        )
    ] == [event.event_id for event in events]


@pytest.mark.parametrize(
    "options", ({"plan_ids": ["bad"]}, {"layer_ids": ["bad"]}, {"as_of": datetime(2026, 1, 1)}, {"as_of": "invalid"})
)
def test_invalid_scope_is_rejected_before_storage_reads(options):
    def refuse(*args, **kwargs):
        raise AssertionError("Invalid report inputs reached storage")

    with pytest.raises((DomainValidationError, ValueError)):
        tuple(project_events(SimpleNamespace(iter_planning_events=refuse), str(uuid4()), **options))


@pytest.mark.parametrize("store", ("filesystem", "postgres"), indirect=True)
def test_report_resolves_only_requested_performer_and_layer_names(store, tmp_path, monkeypatch):
    from kraken_manager.domain.project import LayerType, StructureState
    from kraken_manager.infrastructure.work_plan_reports import planning_report
    from kraken_manager.infrastructure.postgres.projection_store import PostgresProjectionStore
    from tests.test_work_plan_analytics_integration import seed_plan
    from tests.test_work_planning_integration import setup_project

    local, principal, project, layer, performer = setup_project(tmp_path)
    seed_plan(local, principal, project, layer, performer)
    project = local.get_project(project.id)
    unrelated = local.create_layer(
        principal=principal,
        project=project,
        name="Unrelated",
        layer_type=LayerType.METAL,
        order=1,
        idempotency_key="unrelated-layer",
    )
    local.create_manual_performer(name="Unrelated engineer", color="#654321")
    selected_layer = replace(layer, name="Pending archived layer", state=StructureState.ARCHIVED)
    performer_calls, layer_calls = [], []
    list_performers = local.performers.list

    def performers(**options):
        performer_calls.append(options)
        assert options == {"include_archived": True, "performer_ids": (str(performer.id),)}
        return list_performers(**options)

    def refuse_global_layers(*args, **kwargs):
        raise AssertionError("Report must not enumerate every layer")

    monkeypatch.setattr(local.performers, "list", performers)
    with local._uow(str(project.id))() as unit:
        if isinstance(store.events, FilesystemEventStore):
            projection = unit.projections
            projection.save_layer(selected_layer)
            projection.save_layer(replace(unrelated, name="Unrelated pending layer"))
        else:
            import sqlalchemy as sa

            projection = PostgresProjectionStore(store.events.engine)
            projection.metadata.create_all(store.events.engine)
            with store.events.engine.begin() as connection:
                connection.execute(
                    sa.insert(projection.current),
                    [
                        projection._metadata("layer", model, active=None, recorded_at=BASE)
                        for model in (selected_layer, unrelated)
                    ],
                )
        names = projection.layer_names

        def layer_names(project_id, identifiers):
            layer_calls.append((str(project_id), identifiers))
            return names(project_id, identifiers)

        monkeypatch.setattr(projection, "list_layers", refuse_global_layers)
        monkeypatch.setattr(projection, "layer_names", layer_names)
        report_unit = SimpleNamespace(event_store=unit.event_store, acl=unit.acl, projections=projection)
        arguments = dict(
            principal=principal, profile=local.profiles.get(project.storage_profile), performers=local.performers
        )
        report = planning_report(report_unit, project, request={}, **arguments)
        assert report["performer_names"] == {str(performer.id): performer.name}
        assert report["layer_names"] == {str(layer.id): selected_layer.name}
        empty = planning_report(report_unit, project, request={"plan_ids": [str(uuid4())]}, **arguments)
        assert empty["performer_names"] == empty["layer_names"] == {}
        assert len(performer_calls) == 1
        assert layer_calls == [(str(project.id), (str(layer.id),)), (str(project.id), ())]
        assert names(str(uuid4()), (str(layer.id),)) == {}
    assert local._projection(project.id).layer_names(project.id, (str(layer.id),)) == {str(layer.id): layer.name}
