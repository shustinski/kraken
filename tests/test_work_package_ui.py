import json
from zipfile import ZipFile

from PyQt6.QtWidgets import QFileDialog

from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
from tests.test_work_plan_analytics_integration import seed_plan
from tests.test_work_planning_dialog import wait_done
from tests.test_work_planning_integration import setup_project


def test_selected_package_exports_one_work_item_from_planning(qtbot, tmp_path, monkeypatch):
    local, principal, project, layer, performer = setup_project(tmp_path)
    plan, first, _, _, _ = seed_plan(local, principal, project, layer, performer)
    dialog = WorkPlanningDialog(local, principal, project.id, initial_work=(plan.id, first))
    qtbot.addWidget(dialog)
    dialog.show()
    wait_done(qtbot, dialog)
    output = tmp_path / "selected.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), "ZIP"))
    dialog.package_selected.trigger()
    wait_done(qtbot, dialog)
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read("work-package.json"))
    assert manifest["selected_item_ids"] == [first]
    assert manifest["items"][0]["link"] == f"kraken://work/{project.id}/{plan.id}/{first}"
    assert manifest["project"]["name"] == project.name
