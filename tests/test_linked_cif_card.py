from dataclasses import replace
from types import SimpleNamespace

from PyQt6.QtWidgets import QMessageBox

from kraken_hub.presentation.qt.parts.send_selection_review import SendSelectionReviewMixin
from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
from tests.test_work_planning_dialog import click, wait_done

pytest_plugins = ["tests.test_my_work_issued_progress"]


def test_legacy_completed_review_displays_all_frames_checked(issued_review):
    from kraken_hub.presentation.qt.work_frame_issue import IssuedFrameDetails, issue_participant_text
    from kraken_manager.domain.work_orders import WorkOrderState

    _service, _owner, _worker, order = issued_review
    completed = replace(order, state=WorkOrderState.COMPLETED, checked_frame_count=0)
    text = issue_participant_text(
        (order.id,), {order.id: IssuedFrameDetails("Issuer", "Recipient", completed)}, lambda _ru, en: en
    )
    assert "Issued CIF review: Completed · Checked: 2/2" in text


def test_linked_card_launches_for_recipient_and_shows_issuer_real_progress_and_cancel(
    issued_review,
    qtbot,
    monkeypatch,
    tmp_path,
):
    service, owner, worker, order = issued_review
    plan = service.create_work_plan(
        project_id=order.project_id, title="Review", principal=owner.principal, idempotency_key="card-plan"
    )
    for operation, arguments in (
        (
            "add_item",
            {
                "item": {
                    "title": "Review issued CIF",
                    "scope": {
                        "layer_ids": [order.layer_id],
                        "frame_coordinates": [[1, 1], [2, 1]],
                    },
                }
            },
        ),
        ("link_execution", None),
    ):
        arguments = arguments or {"item_id": plan.items[0].id, "work_order_id": order.id}
        plan = service.mutate_work_plan(
            project_id=order.project_id,
            plan_id=plan.id,
            principal=owner.principal,
            expected_revision=plan.revision,
            operation=operation,
            arguments=arguments,
            idempotency_key=operation,
        )

    class Controller(SendSelectionReviewMixin):
        def _launch_managed_plugin(self, plugin, *, arguments):
            self.launch = plugin, arguments

        def _error(self, message):
            raise AssertionError(message)

    controller = Controller()
    controller.service = service
    controller.session = SimpleNamespace(principal=owner.principal)
    queries = []
    work_orders = service.work_orders

    def counted(**kwargs):
        queries.append(kwargs)
        return work_orders(**kwargs)

    monkeypatch.setattr(service, "work_orders", counted)
    dialogs = []
    for principal in (worker, owner.principal):
        dialog = WorkPlanningDialog(
            service,
            principal,
            order.project_id,
            language="English",
            initial_work=(plan.id, plan.items[0].id),
            open_issued_work=controller.open_issued_work,
            cancel_issued_work=controller.cancel_issued_work,
        )
        qtbot.addWidget(dialog)
        dialog.show()
        wait_done(qtbot, dialog)
        dialogs.append(dialog)
    receiver, issuer = dialogs
    assert len(queries) == 2
    assert receiver.open_issued_button.isEnabled()
    assert not issuer.open_issued_button.isEnabled()
    assert issuer.cancel_issued_button.isEnabled()
    assert not receiver.cancel_issued_button.isEnabled()
    assert "Checked: 0/2" in issuer.issue_participants.text()
    click(qtbot, receiver, receiver.open_issued_button)
    assert controller.launch[0] == "contour"
    assert order.destination in controller.launch[1][1]
    assert len(queries) == 3  # One refresh after launch, no second order scan.
    service.report_work_progress(order, checked_frame_count=1, principal=worker, idempotency_key="one-frame")
    click(qtbot, issuer, issuer.refresh_button)
    assert "Checked: 1/2" in issuer.issue_participants.text()
    assert "Issued CIF review: In progress" in issuer.issue_participants.text()
    assert issuer.grab().save(str(tmp_path / "linked-card-progress.png"))
    controller.shell = issuer
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    click(qtbot, issuer, issuer.cancel_issued_button)
    assert "Issued CIF review: Cancelled" in issuer.issue_participants.text()
    assert "Checked: 1/2" in issuer.issue_participants.text()
    assert issuer.selected_item().state == "planned"
    assert not issuer.cancel_issued_button.isEnabled()
    assert issuer.grab().save(str(tmp_path / "linked-card-cancelled.png"))
