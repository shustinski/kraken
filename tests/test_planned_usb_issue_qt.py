"""Qt matrix and card actions deliver the selected frames to a local external package."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QContextMenuEvent
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialogButtonBox, QFileDialog, QFormLayout,
    QLabel, QLineEdit, QMenu, QMessageBox, QProgressDialog, QPushButton,
)

from kraken_core.frame_matrix.qt import FrameSelection
from kraken_hub.presentation.qt.layer_matrix import LayerFrameMatrixWidget
from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
from kraken_manager.domain.identity import Performer, Principal
from kraken_manager.presentation.qt.pages import ProjectWorkspacePage
from tests.test_work_orders import _project_with_frames, _service


def drive_modals(call, steps):
    errors = []
    remaining = list(steps)
    deadline = time.monotonic() + 10
    guard = QTimer()

    def close_after_failure():
        if time.monotonic() >= deadline and not errors:
            errors.append(TimeoutError("Qt issue workflow timed out"))
        if errors:
            widget = QApplication.activePopupWidget() or QApplication.activeModalWidget()
            if widget is not None:
                widget.close()

    def next_step():
        widget = QApplication.activePopupWidget() or QApplication.activeModalWidget()
        if errors:
            return
        if isinstance(widget, QProgressDialog):
            QTimer.singleShot(30, next_step)
            return
        try:
            step = remaining.pop(0)
            if remaining:
                QTimer.singleShot(60, next_step)
            step(widget)
        except Exception as exc:
            errors.append(exc)
            remaining.clear()
            if widget is not None:
                widget.close()

    QTimer.singleShot(60, next_step)
    guard.timeout.connect(close_after_failure)
    guard.start(100)
    try:
        call()
    finally:
        guard.stop()
    assert not errors, errors
    assert not remaining, remaining


@pytest.mark.parametrize("source", ["matrix-once", "matrix-plan", "responsible-card"])
def test_local_vectorize_external_package_from_work_ui(qtbot, tmp_path, source):
    service = _service(tmp_path)
    owner, recipient, project, layer, images, _ = _project_with_frames(service, tmp_path / "source", with_vectors=False)
    responsible = Principal.local(subject="supervisor", display_name="Ответственный")
    service.identities.save(responsible)
    supervisor = service.performers.create(Performer.create(
        name=responsible.display_name, color="#bbbbbb", principal_id=responsible.id,
    ))
    plan = service.create_work_plan(project_id=project.id, title="План выдачи", principal=owner.principal,
                                    idempotency_key="plan")
    card_source = source == "responsible-card"
    actor = responsible if card_source else owner.principal
    view = LayerFrameMatrixWidget(2, 1)
    workspace = ProjectWorkspacePage(matrix_view=view)
    qtbot.addWidget(workspace)
    workspace.show()
    workspace._selected_layer_id = str(layer.id)
    workspace.image_representation_combo.addItem("Images", str(images.id))
    controller = object.__new__(DesktopController)
    controller.service, controller.session = service, SimpleNamespace(principal=actor)
    controller._project_id, controller._workspace = project.id, workspace
    controller.shell = workspace
    controller.plugin_items = {}
    view.set_action_host(controller)
    view.frameActionTriggered.connect(controller._on_matrix_frame_action)
    view.set_selection(FrameSelection.single(1 if card_source else 2, 1))
    qtbot.wait(10)
    usb = tmp_path / "usb"
    usb.mkdir()

    def choose_menu(menu):
        assert isinstance(menu, QMenu)
        entry = next(action for action in menu.actions() if action.text() == "Создать работу по кадрам…")
        qtbot.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(entry).center())

    def issue_now(choice):
        assert isinstance(choice, QMessageBox) and choice.text() == "Выбрано кадров: 1"
        view.set_selection(FrameSelection.single(1, 1))
        next(button for button in choice.buttons() if button.text() == "Выдать сейчас…").click()

    def fill_issue(dialog):
        assert dialog.windowTitle() == "Выдать работу"
        form = dialog.findChildren(QFormLayout)[0]

        def field(label):
            index = next(row for row in range(form.rowCount())
                         if (item := form.itemAt(row, QFormLayout.ItemRole.LabelRole))
                         and isinstance(item.widget(), QLabel) and item.widget().text() == label)
            return form.itemAt(index, QFormLayout.ItemRole.FieldRole).widget()

        assert field("Выбрано кадров").text() == "1"
        plan_box = dialog.findChild(QComboBox, "issueWorkPlan")
        if card_source:
            assert plan_box is None and field("Исполнитель").currentData() == recipient.id
        elif source == "matrix-plan":
            plan_box.setCurrentIndex(plan_box.findData(plan.id))
            dialog.findChild(QLineEdit, "issueWorkTitle").setText("Векторизовать кадр 2")
            dialog.findChild(QLineEdit, "issueAcceptanceCriterion").setText("CIF сохранён")
            field("Ответственный").setCurrentIndex(field("Ответственный").findData(supervisor.id))
        else:
            assert plan_box.currentData() is None
        field("Работа").setCurrentIndex(field("Работа").findData("vectorize"))
        field("Исполнитель").setCurrentIndex(field("Исполнитель").findData(recipient.id))
        assert field("Куда поместить").currentData() == "external"
        next(button for button in dialog.findChildren(QPushButton) if button.text() == "Выбрать…").click()
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    def choose_usb(picker):
        assert isinstance(picker, QFileDialog)
        picker.setDirectory(str(usb))
        picker.accept()

    messages = []

    def confirm(box):
        assert isinstance(box, QMessageBox)
        messages.append((box.windowTitle(), box.text()))
        box.accept()

    if card_source:
        plan = service.mutate_work_plan(
            principal=owner.principal, project_id=project.id, plan_id=plan.id,
            operation="add_item", expected_revision=plan.revision, idempotency_key="card",
            arguments={"item": {"title": "Векторизовать кадр 2", "assignment": {"performer_id": recipient.id},
                                "responsible": {"performer_id": supervisor.id},
                                "scope": {"layer_ids": [layer.id], "frame_coordinates": [[2, 1]]}}},
        )
        planning = WorkPlanningDialog(service, actor, project.id, initial_work=(plan.id, plan.items[0].id),
                                      issue_planned_frames=controller.issue_planned_frames)
        qtbot.addWidget(planning)
        planning.show()
        qtbot.waitUntil(lambda: planning._worker is None)
        assert planning.issue_button.isEnabled()
        drive_modals(planning.issue_button.click, [fill_issue, choose_usb, confirm])
        qtbot.waitUntil(lambda: planning._worker is None)
        assert not planning.issue_button.isEnabled()
    else:
        position = view.mapFromScene(view.scene_rect_for_frame(2, 1).center())
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, position, view.viewport().mapToGlobal(position))
        drive_modals(lambda: QApplication.sendEvent(view.viewport(), event),
                    [choose_menu, issue_now, fill_issue, choose_usb, confirm])

    assert messages[0][0] == "Работа выдана", messages
    (order,) = service.work_orders()
    assert order.created_by == actor.id and order.assignee_id == recipient.id
    assert [(c.x, c.y) for c in order.selection.iter_coordinates()] == [(2, 1)]
    (package,) = usb.iterdir()
    assert package == Path(order.destination)
    assert [path.name for path in (package / "images").iterdir()] == ["2_1.png"]
    assert (package / "images" / "2_1.png").read_bytes() == b"image-b"
    manifest = json.loads((package / "job.json").read_text("utf-8"))
    assert [(item["x"], item["y"]) for item in manifest["inputs"]] == [(2, 1)]
    items = service.get_work_plan(project.id, plan.id).items
    if source == "matrix-once":
        assert not items
    else:
        (item,) = items
        assert item.work_order_ids == (order.id,)
        assert item.scope.frame_ids == (project.frame_id_at(2, 1),)
        assert item.assignment.performer_id == recipient.id and item.responsible.performer_id == supervisor.id
