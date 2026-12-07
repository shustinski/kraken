from uuid import uuid4

import pytest

from kraken_manager.domain.common import InvalidStateTransition
from tests.test_work_plan_analytics_integration import seed_plan
from tests.test_work_planning_integration import setup_project


def test_archive_keeps_work_identity_and_reported_history(tmp_path):
    local, principal, project, layer, performer = setup_project(tmp_path)
    plan, first, second, _, _ = seed_plan(local, principal, project, layer, performer)

    def archive(item_id, archived):
        nonlocal plan
        plan = local.mutate_work_plan(
            project_id=project.id, plan_id=plan.id, principal=principal, expected_revision=plan.revision,
            operation="set_item_archive", arguments={"item_id": item_id, "archived": archived},
            idempotency_key=str(uuid4()),
        )

    with pytest.raises(InvalidStateTransition):
        archive(second, True)
    archive(first, True)
    assert plan.item(first).archived
    assert local.get_work_plan(project.id, plan.id).item(first).archived
    report = local.work_plan_analytics(project.id, principal=principal)
    assert report["summary"]["reported_effort_hours"] == 3
    assert next(row for row in report["items"] if row["item_id"] == first)["archived"]
    archive(first, False)
    assert not plan.item(first).archived


def test_board_can_hide_and_reopen_an_archived_task(qtbot, tmp_path):
    from PyQt6.QtCore import QSettings

    from kraken_hub.presentation.qt.work_plan_board import WorkPlanBoardWidget
    from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
    from tests.test_work_plan_board import wait_board
    from tests.test_work_planning_dialog import click, wait_done

    local, principal, project, layer, performer = setup_project(tmp_path)
    plan, first, _, _, _ = seed_plan(local, principal, project, layer, performer)
    dialog = WorkPlanningDialog(local, principal, project.id, initial_work=(plan.id, first))
    qtbot.addWidget(dialog)
    dialog.show()
    wait_done(qtbot, dialog)
    click(qtbot, dialog, dialog.archive_work)
    assert dialog.selected_item().id == first and dialog.selected_item().archived
    settings = QSettings(str(tmp_path / "board.ini"), QSettings.Format.IniFormat)
    board = WorkPlanBoardWidget(local, principal, project.id, settings=settings)
    qtbot.addWidget(board)
    board.show()
    wait_board(qtbot, board)
    assert board.columns["accepted"].count() == 0
    board.include_archive.setChecked(True)
    assert board.columns["accepted"].count() == 1
    click(qtbot, dialog, dialog.archive_work)
    board.refresh()
    wait_board(qtbot, board)
    board.include_archive.setChecked(False)
    assert board.columns["accepted"].count() == 1
