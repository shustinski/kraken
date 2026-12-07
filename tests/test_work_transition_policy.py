from uuid import uuid4

import pytest

from kraken_manager.domain.common import DomainValidationError, InvalidStateTransition
from tests.test_work_planning_integration import setup_project


def test_plan_transition_policy_persists_and_enforces_required_reasons(tmp_path):
    local, principal, project, _, performer = setup_project(tmp_path)
    plan = local.create_work_plan(project_id=project.id, principal=principal, title="Policy", idempotency_key="plan")

    def mutate(operation, arguments):
        nonlocal plan
        plan = local.mutate_work_plan(
            project_id=project.id, plan_id=plan.id, principal=principal, expected_revision=plan.revision,
            operation=operation, arguments=arguments, idempotency_key=str(uuid4()),
        )

    mutate("add_item", {"item": {"title": "Inspect", "assignment": {"performer_id": performer.id}}})
    item_id = plan.items[0].id
    mutate("configure_workflow", {
        "disabled": [["planned", "cancelled"]],
        "reason_required": [["in_review", "running"]],
        "start_requires_estimate": True,
        "start_requires_deadline": True,
    })
    mutate("transition", {"state": "active"})
    with pytest.raises(InvalidStateTransition):
        mutate("move_item", {"item_id": item_id, "state": "cancelled"})
    with pytest.raises(DomainValidationError, match="оценку"):
        mutate("move_item", {"item_id": item_id, "state": "running"})
    mutate("revise_item", {"item_id": item_id, "estimate": {"effort_hours": 6}})
    with pytest.raises(DomainValidationError, match="срок"):
        mutate("move_item", {"item_id": item_id, "state": "running"})
    mutate("revise_item", {
        "item_id": item_id,
        "estimate": {"effort_hours": 6, "planned_finish": "2026-12-30T15:00:00+00:00"},
    })
    mutate("move_item", {"item_id": item_id, "state": "running"})
    mutate("record_progress", {"item_id": item_id, "fraction": 1, "actual_effort_hours": 2})
    mutate("move_item", {"item_id": item_id, "state": "in_review"})
    with pytest.raises(DomainValidationError, match="причину"):
        mutate("move_item", {"item_id": item_id, "state": "running"})
    mutate("move_item", {"item_id": item_id, "state": "running", "reason": "Нужна повторная проверка"})
    assert local.get_work_plan(project.id, plan.id) == plan
    assert plan.items[0].attempt == 2
    report = local.work_plan_analytics(project.id, principal=principal)
    assert report["return_reasons"] == {"Нужна повторная проверка": 1}


def test_workflow_editor_hides_disabled_transition_and_requires_reason(qtbot, tmp_path):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QTableWidget

    from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
    from tests.test_work_planning_dialog import click, wait_done

    service, principal, project, _, performer = setup_project(tmp_path)
    dialog = WorkPlanningDialog(service, principal, project.id, language="English")
    qtbot.addWidget(dialog)
    dialog.show()
    wait_done(qtbot, dialog)
    dialog.plan_title.setText("Inspect")
    click(qtbot, dialog, dialog.create_button)
    dialog.performer.setCurrentIndex(dialog.performer.findData(performer.id))
    dialog.item_title.setText("Inspect source")
    click(qtbot, dialog, dialog.add_button)

    def custom_rules():
        editor = QApplication.activeModalWidget()
        table = editor.findChild(QTableWidget)
        for row in range(table.rowCount()):
            source, target = (table.item(row, col).text() for col in (0, 1))
            if (source, target) == ("planned", "cancelled"):
                table.cellWidget(row, 2).setChecked(False)
            if (source, target) == ("planned", "running"):
                table.cellWidget(row, 3).setChecked(True)
        editor.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()

    QTimer.singleShot(0, custom_rules)
    click(qtbot, dialog, dialog.workflow_button)
    click(qtbot, dialog, dialog.activate_button)
    assert dialog.target_state.findData("cancelled") < 0
    dialog.target_state.setCurrentIndex(dialog.target_state.findData("running"))
    assert not dialog.move_button.isEnabled()
    dialog.reason.setText("Approved by the lead")
    click(qtbot, dialog, dialog.move_button)
    assert dialog.selected_item().state == "running"
