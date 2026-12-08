from dataclasses import replace

import pytest

from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
from kraken_manager.domain.common import DomainValidationError
from kraken_manager.domain.planning import AcceptanceCriterion, WorkAssignment, WorkPlan, WorkScope
from tests.test_work_planning import change, plan_with_items, uid
from tests.test_work_planning_dialog import click, wait_done
from tests.test_work_planning_integration import PlanningService, setup_project
from tests.test_hub_embedded_service_parts.memory_secret_store import MemorySecretStoreMixin


def viewing_plan():
    plan = plan_with_items()
    item = replace(
        plan.items[0],
        scope=WorkScope(layer_ids=(uid(),), frame_ids=(uid(),)),
        criteria=(AcceptanceCriterion(uid(), "Frames viewed", requires_evidence=False),),
    )
    return change(replace(plan, items=(item,)), "transition", "active")


def test_confirm_viewed_completes_atomically_and_preserves_file_acceptance():
    plan = viewing_plan()
    item = plan.items[0]
    reviewer = uid()
    confirmed = change(plan, "confirm_viewed", item.id, reviewer_id=reviewer)
    assert confirmed.revision == plan.revision + 1
    assert confirmed.items[0].state == "accepted"
    assert confirmed.items[0].progress.fraction == 1
    assert confirmed.items[0].criteria[0].reviewed_by == reviewer
    assert confirmed.items[0].criteria[0].evidence_version_ids == ()
    assert type(plan).from_dict(confirmed.to_dict()) == confirmed
    regular = replace(item, criteria=(AcceptanceCriterion(uid(), "Attach mask"),))
    for incompatible in (
        regular,
        replace(regular, kind="defect"),
        replace(regular, scope=WorkScope()),
        replace(regular, scope=replace(item.scope, layer_ids=(uid(), uid()))),
    ):
        with pytest.raises(DomainValidationError):
            change(replace(plan, items=(incompatible,)), "confirm_viewed", item.id, reviewer_id=reviewer)


def test_legacy_matrix_viewing_criterion_is_narrowly_recognized():
    plan = plan_with_items()
    old = AcceptanceCriterion(uid(), "Проверены выбранные кадры, результат прикреплён к задаче.")
    item = replace(plan.items[0], scope=WorkScope(layer_ids=(uid(),), frame_ids=(uid(),)), criteria=(old,))
    plan = change(replace(plan, items=(item,)), "transition", "active")
    result = change(plan, "confirm_viewed", item.id, reviewer_id=uid())
    assert result.items[0].criteria[0].satisfied
    assert not result.items[0].criteria[0].requires_evidence
    for incompatible in (replace(item, kind="defect"), replace(item, criteria=(replace(old, description="Other"),))):
        with pytest.raises(DomainValidationError):
            change(replace(plan, items=(incompatible,)), "confirm_viewed", item.id, reviewer_id=uid())


def test_task_card_views_exact_scope_then_confirms_without_file_durably(qtbot, tmp_path):
    service, principal, project, layer, performer = setup_project(tmp_path)
    plan = service.create_work_plan(project_id=project.id, title="View", principal=principal, idempotency_key="plan")

    def mutate(operation, arguments):
        nonlocal plan
        plan = service.mutate_work_plan(
            project_id=project.id,
            plan_id=plan.id,
            principal=principal,
            expected_revision=plan.revision,
            operation=operation,
            arguments=arguments,
            idempotency_key=uid(),
        )

    mutate(
        "add_item",
        {
            "item": {
                "title": "View frames",
                "assignment": {"performer_id": performer.id},
                "scope": {"layer_ids": [layer.id], "frame_coordinates": [[2, 1], [1, 2]]},
                "criteria": [{"description": "Frames viewed", "requires_evidence": False}],
            }
        },
    )
    mutate("transition", {"state": "active"})
    opened = []

    def open_frames(project_id, scope):
        opened.append((project_id, scope))
        return True

    dialog = WorkPlanningDialog(
        service,
        principal,
        project.id,
        initial_work=(plan.id, plan.items[0].id),
        open_work_frames=open_frames,
        language="English",
    )
    qtbot.addWidget(dialog)
    dialog.show()
    wait_done(qtbot, dialog)
    assert not dialog.confirm_viewed_button.isEnabled()
    click(qtbot, dialog, dialog.view_frames_button)
    assert opened == [(project.id, plan.items[0].scope)]
    click(qtbot, dialog, dialog.confirm_viewed_button)
    assert dialog.selected_item().state == "accepted", dialog.status.text()
    assert not dialog.confirm_viewed_button.isEnabled()
    reopened = PlanningService(service.data_dir, secret_store=MemorySecretStoreMixin._memory_secret_store())
    saved = reopened.get_work_plan(project.id, plan.id)
    assert saved.items[0].criteria[0].reviewed_by == principal.id
    assert saved.items[0].criteria[0].evidence_version_ids == ()
    assert saved.items[0].state == "accepted"


def test_assigned_viewer_can_confirm_but_other_viewer_cannot(tmp_path):
    from kraken_manager.domain.identity import Principal, ProjectRole
    from kraken_manager.application.errors import AuthorizationError
    from tests.test_work_planning import app_context

    _unused, events, service, context = app_context(tmp_path)
    actor = Principal.local(subject="executor", display_name="Executor")
    other = Principal.local(subject="other", display_name="Other")
    source = viewing_plan()
    item = replace(source.items[0], assignment=WorkAssignment(uid(), actor.id))
    plan = WorkPlan.create(_unused.project_id, "View")
    service.create(plan, **context)
    for operation, arguments in (("add_item", {"item": item}), ("transition", {"state": "active"})):
        plan = service.execute(
            plan.id, expected_revision=plan.revision, operation=operation, arguments=arguments, **context
        )
    args = dict(
        expected_revision=plan.revision,
        operation="confirm_viewed",
        arguments={"item_id": item.id},
        storage=context["storage"],
        roles=(ProjectRole.VIEWER,),
        idempotency_key="confirm",
    )
    with pytest.raises(AuthorizationError):
        service.execute(plan.id, principal=other, **args)
    with pytest.raises(AuthorizationError, match="verified"):
        service.execute(plan.id, principal=replace(actor, provider="gitlab", issuer="https://gitlab.example"), **args)
    confirmed = service.execute(plan.id, principal=actor, **args)
    assert confirmed.items[0].state == "accepted"
    assert confirmed.items[0].criteria[0].reviewed_by == actor.id
    assert service.execute(plan.id, principal=actor, **args) == confirmed


def test_matrix_task_can_explicitly_require_a_result_file(qtbot, tmp_path):
    service, principal, project, layer, performer = setup_project(tmp_path)
    service.create_work_plan(project_id=project.id, title="Inspect", principal=principal, idempotency_key="plan")
    dialog = WorkPlanningDialog(service, principal, project.id, matrix_scope=(layer.id, ((1, 1),)), language="English")
    qtbot.addWidget(dialog)
    dialog.show()
    wait_done(qtbot, dialog)
    assert dialog.viewing_only.isChecked()
    dialog.viewing_only.setChecked(False)
    dialog.item_title.setText("Inspect with evidence")
    dialog.performer.setCurrentIndex(dialog.performer.findData(performer.id))
    click(qtbot, dialog, dialog.add_button)
    assert dialog.selected_item().criteria[0].requires_evidence
    assert not dialog.selected_item().is_frame_viewing
    assert not dialog.confirm_viewed_button.isVisible()


def test_evidence_cannot_be_waived_outside_frame_viewing_tasks():
    item = viewing_plan().items[0]
    for changes in (
        {"kind": "defect"},
        {"scope": WorkScope()},
        {"scope": replace(item.scope, layer_ids=(uid(), uid()))},
    ):
        with pytest.raises(DomainValidationError):
            replace(item, **changes)


def test_explicit_layer_viewing_can_confirm_but_linked_execution_cannot():
    plan = viewing_plan()
    item = replace(plan.items[0], scope=replace(plan.items[0].scope, frame_ids=()))
    plan = replace(plan, items=(item,))
    assert change(plan, "confirm_viewed", item.id, reviewer_id=uid()).items[0].state == "accepted"
    for linked in (replace(item, work_order_ids=(uid(),)), replace(item, plugin_job_ids=(uid(),))):
        with pytest.raises(DomainValidationError):
            change(replace(plan, items=(linked,)), "confirm_viewed", item.id, reviewer_id=uid())


def test_layer_viewing_creation_supplies_confirmation_criterion(qtbot, tmp_path):
    from tests.test_work_planning_dialog import check_layer

    service, principal, project, layer, performer = setup_project(tmp_path)
    service.create_work_plan(project_id=project.id, title="View layer", principal=principal, idempotency_key="plan")
    dialog = WorkPlanningDialog(service, principal, project.id, language="English")
    qtbot.addWidget(dialog)
    dialog.show()
    wait_done(qtbot, dialog)
    assert not dialog.viewing_only.isChecked()
    check_layer(dialog, layer.id)
    assert dialog.viewing_only.isEnabled()
    dialog.viewing_only.setChecked(True)
    dialog.item_title.setText("View entire layer")
    dialog.performer.setCurrentIndex(dialog.performer.findData(performer.id))
    assert not dialog.criterion_description.text()
    click(qtbot, dialog, dialog.add_button)
    item = dialog.selected_item()
    assert item.scope.layer_ids == (layer.id,)
    assert item.scope.frame_ids == ()
    assert item.is_frame_viewing
    assert item.criteria[0].description == "Layer viewing confirmed"
    assert not item.criteria[0].requires_evidence
