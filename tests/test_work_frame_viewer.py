from types import SimpleNamespace
from uuid import uuid4

from PIL import Image
from PyQt6.QtWidgets import QDialog, QLabel, QMessageBox, QPushButton, QWidget
import pytest

from kraken_hub.presentation.qt import work_frame_viewer as viewer
from kraken_manager.domain.planning import WorkScope
from kraken_manager.domain.project import RepresentationKind


def test_view_task_frames_opens_assigned_originals_in_order(qtbot, monkeypatch):
    layer, first, second, extra = (str(uuid4()) for _ in range(4))
    scope = WorkScope((layer,), (second, first))
    frames = [SimpleNamespace(frame_id=key, artifact_version_id=key, x=x, y=1, sha256=key)
              for x, key in enumerate((first, second, extra), start=1)]
    exports = []

    def export(project, version, target):
        exports.append((project, version.sha256))
        Image.new("RGB", (20, 16), "red").save(target)

    service = SimpleNamespace(
        list_representations=lambda project, layer_id: [SimpleNamespace(kind=RepresentationKind.IMAGE, active=True, id="im")],
        frame_cells=lambda *args, **kwargs: frames,
        artifact_version=lambda project, key: SimpleNamespace(sha256=key, filename="source.tif"),
        export_artifact_version=export,
    )
    shell = QWidget()
    qtbot.addWidget(shell)
    controller = SimpleNamespace(service=service, shell=shell)
    captions = []

    def navigate(dialog):
        captions.append(dialog.findChild(QLabel, "workFramePosition").text())
        next(btn for btn in dialog.findChildren(QPushButton) if btn.text() == "Следующий").click()
        captions.append(dialog.findChild(QLabel, "workFramePosition").text())
        dialog.accept()

    monkeypatch.setattr(QDialog, "exec", navigate)
    assert viewer.open_work_frames(controller, "project", scope)
    assert exports == [("project", second), ("project", first)]
    assert captions == ["Кадр 2, 1 · 1 из 2", "Кадр 1, 1 · 2 из 2"]
    frames.pop(0)
    with pytest.raises(ValueError, match="для 1 кадров"):
        viewer._assigned_images(service, "project", scope)


def test_issuer_can_cancel_selected_task_on_board(qtbot, tmp_path, monkeypatch):
    from tests.test_work_plan_board import setup_board, wait_board

    board, service, _, project, _, _, plan, first, second, _ = setup_board(qtbot, tmp_path)
    board.show_task(board.columns["blocked"].item(0))
    assert board.cancel_task.isVisible()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    board.cancel_task.click()
    wait_board(qtbot, board)
    updated = service.get_work_plan(project.id, plan.id)
    assert updated.item(second).state.value == "cancelled"
    assert updated.item(first).state.value == "accepted"


def test_board_confirms_viewed_frames_without_an_attachment(qtbot, tmp_path):
    from tests.test_work_plan_board import setup_board, wait_board

    board, service, principal, project, layer, performer, plan, *_ = setup_board(qtbot, tmp_path)
    item = {"title": "Просмотр", "scope": {"layer_ids": [layer.id], "frame_coordinates": [[1, 1]]},
            "assignment": {"performer_id": performer.id},
            "criteria": [{"description": "Просмотрен кадр", "required": True, "requires_evidence": False}]}
    updated = service.mutate_work_plan(project_id=project.id, plan_id=plan.id, principal=principal,
                                       expected_revision=plan.revision, operation="add_item",
                                       arguments={"item": item}, idempotency_key="add-view-task")
    calls = []
    def open_frames(project_id, scope):
        calls.append((project_id, scope.frame_ids))
        return True

    board._open_work_frames = open_frames
    board.refresh()
    wait_board(qtbot, board)
    row = next(row for row in board.report["items"] if row["title"] == item["title"])
    board._show_row(row)
    assert not board.confirm_view.isEnabled()
    board.view_frames.click()
    assert calls == [(project.id, (project.frame_id_at(1, 1),))]
    assert board.confirm_view.isEnabled()
    board.confirm_view.click()
    wait_board(qtbot, board)
    result = service.get_work_plan(project.id, plan.id).item(updated.items[-1].id)
    assert result.state.value == "accepted"
    assert result.criteria[0].evidence_version_ids == ()
