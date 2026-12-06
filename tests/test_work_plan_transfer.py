"""Cross-plan transfers preserve identity and commit both snapshots together."""

from dataclasses import replace
from datetime import UTC, datetime
import os
from uuid import uuid4

import pytest

from kraken_manager.application.errors import AuthorizationError, ConcurrencyError, ConflictError, NotFoundError
from kraken_manager.application.planning import WorkPlanningService
from kraken_manager.application.work_plan_transfer import WorkPlanTransferService
from kraken_manager.domain.common import DomainValidationError, InvalidStateTransition
from kraken_manager.domain.identity import Principal, ProjectRole
from kraken_manager.domain.planning import (
    AcceptanceCriterion,
    AppliedPlanTemplate,
    ProjectMilestone,
    WorkAssignment,
    WorkDependency,
    WorkEstimate,
    WorkItem,
    WorkItemKind,
    WorkItemState,
    WorkPlan,
    WorkProgress,
    WorkScope,
)
from kraken_manager.infrastructure.filesystem import (
    FilesystemEventStore,
    LocalProjectUnitOfWorkFactory,
    filesystem_storage_profile,
)


@pytest.fixture(params=("filesystem", "postgres"))
def setup(request, tmp_path):
    project_id = str(uuid4())
    if request.param == "filesystem":
        factory = LocalProjectUnitOfWorkFactory(tmp_path, project_id, identities=None, acl=None)
        events = FilesystemEventStore(tmp_path, project_id)
    else:
        url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
        if not url:
            pytest.skip("KRAKEN_TEST_POSTGRES_URL is not set")
        import sqlalchemy as sa
        from kraken_manager.infrastructure.postgres.event_store import PostgresEventStore
        from kraken_manager.infrastructure.postgres.unit_of_work import PostgresUnitOfWork

        schema = "work_transfer_" + uuid4().hex
        admin = sa.create_engine(url, connect_args={"connect_timeout": 5})
        with admin.begin() as connection:
            connection.execute(sa.schema.CreateSchema(schema))
        engine = sa.create_engine(url, connect_args={"options": f"-csearch_path={schema}"})

        def cleanup():
            engine.dispose()
            with admin.begin() as connection:
                connection.execute(sa.schema.DropSchema(schema, cascade=True))
            admin.dispose()

        request.addfinalizer(cleanup)
        events = PostgresEventStore(engine, create_schema_for_tests=True)

        def factory():
            return PostgresUnitOfWork(engine, None)

    principal = Principal.local(subject="transfer", display_name="Transfer owner")
    context = dict(principal=principal, storage=filesystem_storage_profile(), roles=(ProjectRole.ADMIN,))
    source = WorkPlan.create(project_id, "Source")
    target = WorkPlan.create(project_id, "Target")
    item = WorkItem.create(
        "Preserve me",
        description="Details",
        kind=WorkItemKind.RESEARCH,
        priority=2,
        estimate=WorkEstimate(
            effort_hours=3,
            planned_start=datetime(2026, 12, 7, tzinfo=UTC),
            planned_finish=datetime(2026, 12, 8, tzinfo=UTC),
        ),
        assignment=WorkAssignment(str(uuid4()), str(principal.id)),
        scope=WorkScope(layer_ids=(str(uuid4()),), frame_ids=(str(uuid4()),)),
        criteria=(AcceptanceCriterion(str(uuid4()), "Check all frames"),),
    )
    with factory() as unit:
        service = WorkPlanningService(unit.event_store)
        service.create(source, **context)
        service.create(target, **context)
        source = service.execute(
            source.id, expected_revision=0, operation="add_item", arguments={"item": item}, **context
        )
        unit.commit()
    arguments = dict(
        project_id=project_id,
        expected_revision=source.revision,
        target_expected_revision=target.revision,
        idempotency_key="transfer",
        **context,
    )
    return factory, events, source, target, item, arguments


def transfer(setup, **changes):
    factory, _, source, target, item, arguments = setup
    with factory() as unit:
        result = WorkPlanTransferService(unit).transfer(source.id, target.id, item.id, **(arguments | changes))
        unit.commit()
        return result


def test_preserves_fields_redirect_and_replays_original_result(setup):
    factory, events, source, target, item, args = setup
    moved_source, moved_target = transfer(setup)
    service = WorkPlanningService(events)
    assert service.load(source.id) == moved_source
    assert service.load(target.id) == moved_target
    assert not moved_source.items
    assert moved_target.item(item.id) == item
    assert (moved_source.revision, moved_target.revision) == (source.revision + 1, target.revision + 1)
    incoming = events.load_stream(service.stream_id(target.id), latest_only=True)[0]
    assert incoming.payload["transfer_source"] == {
        "plan_id": source.id,
        "item_id": item.id,
        "through_revision": source.revision + 1,
    }
    assert WorkPlanTransferService.resolve(events, source.project_id, source.id, item.id) == (moved_target, item)
    with factory() as unit:
        WorkPlanningService(unit.event_store).execute(
            target.id,
            expected_revision=moved_target.revision,
            operation="revise_item",
            arguments={"item_id": item.id, "title": "Later edit"},
            **{key: args[key] for key in ("principal", "storage", "roles")},
        )
        unit.commit()
    assert transfer(setup) == (moved_source, moved_target)
    assert service.load(target.id).item(item.id).title == "Later edit"
    with pytest.raises(ConflictError):
        transfer(setup, target_expected_revision=999)


@pytest.mark.parametrize("field", ["expected_revision", "target_expected_revision"])
def test_stale_either_revision_has_no_partial_write(setup, field):
    _, events, source, target, _, _ = setup
    with pytest.raises(ConcurrencyError):
        transfer(setup, **{field: 999})
    assert WorkPlanningService(events).load(source.id) == source
    assert WorkPlanningService(events).load(target.id) == target


def test_second_append_failure_rolls_back_both_plans(setup, monkeypatch):
    factory, events, source, target, item, arguments = setup
    with pytest.raises(RuntimeError, match="injected second append"):
        with factory() as unit:
            append = unit.event_store.append
            calls = []

            def fail_second(*args, **kwargs):
                calls.append(args[0])
                if len(calls) == 2:
                    raise RuntimeError("injected second append")
                return append(*args, **kwargs)

            monkeypatch.setattr(unit.event_store, "append", fail_second)
            WorkPlanTransferService(unit).transfer(source.id, target.id, item.id, **arguments)
            unit.commit()
    assert WorkPlanningService(events).load(source.id) == source
    assert WorkPlanningService(events).load(target.id) == target
    assert not events.find_by_idempotency_key(source.project_id, "transfer")
    assert transfer(setup)[1].item(item.id) == item


def test_permissions_and_project_boundary(setup):
    _, events, source, target, _, _ = setup
    with pytest.raises(AuthorizationError):
        transfer(setup, roles=(ProjectRole.VIEWER,))
    with pytest.raises(NotFoundError):
        transfer(setup, project_id=str(uuid4()))
    assert WorkPlanningService(events).load(source.id) == source
    assert WorkPlanningService(events).load(target.id) == target


def test_old_link_follows_multiple_transfers(setup):
    factory, events, source, target, item, arguments = setup
    _, moved_target = transfer(setup)
    third = WorkPlan.create(source.project_id, "Third")
    context = {key: arguments[key] for key in ("principal", "storage", "roles")}
    with factory() as unit:
        WorkPlanningService(unit.event_store).create(third, **context)
        _, destination = WorkPlanTransferService(unit).transfer(
            target.id,
            third.id,
            item.id,
            project_id=source.project_id,
            expected_revision=moved_target.revision,
            target_expected_revision=0,
            idempotency_key="second-transfer",
            **context,
        )
        unit.commit()
    assert WorkPlanTransferService.resolve(events, source.project_id, source.id, item.id) == (destination, item)
    assert WorkPlanTransferService.resolve(events, source.project_id, target.id, item.id) == (destination, item)
    with pytest.raises(NotFoundError):
        WorkPlanTransferService.resolve(events, str(uuid4()), source.id, item.id)
    with pytest.raises(NotFoundError):
        WorkPlanTransferService.resolve(events, source.project_id, source.id, str(uuid4()))


@pytest.mark.parametrize(
    "case",
    [
        "parent",
        "child",
        "dependency",
        "milestone",
        "template",
        "started",
        "terminal",
        "execution",
        "plugin_execution",
        "attempt",
        "fraction",
        "effort",
    ],
)
def test_domain_rejects_unsafe_transfer(case):
    source = WorkPlan.create(str(uuid4()), "Source")
    target = WorkPlan.create(source.project_id, "Target")
    item = WorkItem.create("Task")
    other = WorkItem.create("Related")
    if case == "parent":
        item = replace(item, parent_id=other.id)
    elif case == "child":
        other = replace(other, parent_id=item.id)
    elif case == "started":
        item = replace(
            item,
            state=WorkItemState.BLOCKED,
            blocking_reason="Wait",
            attempt=1,
            progress=WorkProgress(started_at=datetime.now(UTC)),
        )
    elif case == "terminal":
        item = replace(item, state=WorkItemState.CANCELLED)
    elif case == "execution":
        item = replace(item, work_order_ids=(str(uuid4()),))
    elif case == "plugin_execution":
        item = replace(item, plugin_job_ids=(str(uuid4()),))
    elif case in {"attempt", "fraction", "effort"}:
        item = replace(
            item,
            state=WorkItemState.BLOCKED,
            blocking_reason="Wait",
            attempt=int(case == "attempt"),
            progress=WorkProgress(
                fraction=0.5 if case == "fraction" else 0, actual_effort_hours=1 if case == "effort" else 0
            ),
        )
    source = replace(source, items=(item, other))
    if case == "dependency":
        source = replace(source, dependencies=(WorkDependency(item.id, other.id),))
    elif case == "milestone":
        source = replace(source, milestones=(ProjectMilestone(str(uuid4()), "Release", (item.id,)),))
    elif case == "template":
        source = replace(
            source, template_applications=(AppliedPlanTemplate(str(uuid4()), str(uuid4()), 1, "a" * 64, (item.id,)),)
        )
    with pytest.raises((DomainValidationError, InvalidStateTransition)):
        source.transfer_item(item.id, target, expected_revision=0, target_expected_revision=0)


def test_domain_preserves_blocked_unstarted_work_and_rejects_return_cycle():
    source = WorkPlan.create(str(uuid4()), "Source")
    target = WorkPlan.create(source.project_id, "Target")
    item = WorkItem.create("Blocked", state=WorkItemState.BLOCKED, blocking_reason="Awaiting input")
    source = replace(source, items=(item,))
    source, target = source.transfer_item(item.id, target, expected_revision=0, target_expected_revision=0)
    assert target.item(item.id) == item
    assert WorkPlan.from_dict(source.to_dict()) == source
    with pytest.raises(DomainValidationError):
        target.transfer_item(item.id, source, expected_revision=1, target_expected_revision=1)


@pytest.mark.parametrize("case", ["same_plan", "other_project", "duplicate_item", "terminal_target"])
def test_domain_rejects_invalid_target(case):
    from kraken_manager.domain.planning import WorkPlanState

    source = WorkPlan.create(str(uuid4()), "Source")
    item = WorkItem.create("Task")
    source = replace(source, items=(item,))
    target = WorkPlan.create(source.project_id, "Target")
    if case == "same_plan":
        target = source
    elif case == "other_project":
        target = replace(target, project_id=str(uuid4()))
    elif case == "duplicate_item":
        target = replace(target, items=(item,))
    elif case == "terminal_target":
        target = replace(target, state=WorkPlanState.CANCELLED)
    with pytest.raises((DomainValidationError, InvalidStateTransition)):
        source.transfer_item(item.id, target, expected_revision=0, target_expected_revision=0)
