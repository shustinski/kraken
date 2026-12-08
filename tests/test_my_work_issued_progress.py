"""Issuer visibility and explicit checked-frame reports survive cancellation."""
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from kraken_hub.presentation.qt.parts.my_work_panel import _my_work_panel
from kraken_hub.presentation.qt.parts.send_selection_review import SendSelectionReviewMixin
from kraken_manager.application.errors import AuthorizationError, ConcurrencyError
from kraken_manager.domain.common import DomainValidationError, InvalidStateTransition
from kraken_manager.domain.identity import Principal, ProjectRole, ProjectRoleAssignment
from kraken_manager.domain.work_orders import WorkOrderState
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model
from tests.test_work_orders import _project_with_frames, _service


@pytest.fixture
def issued_review(tmp_path):
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / "source")
    worker = Principal.local(subject="worker", display_name="Исполнитель")
    service.identities.save(worker)
    service.identities.assign(ProjectRoleAssignment.create(
        project_id=project.id, principal_id=worker.id, role=ProjectRole.VIEWER, assigned_by=owner.principal.id,
    ))
    service.performers.update(replace(performer, principal_id=worker.id))
    destination = tmp_path / "usb"
    destination.mkdir()
    order = service.issue_work(
        principal=owner.principal, project_id=project.id, layer_id=layer.id, kind="vector_review",
        placement="external", assignee_id=performer.id, coordinates=((1, 1), (2, 1)),
        image_representation_id=str(images.id), vector_representation_id=str(vectors.id),
        destination_parent=destination, idempotency_key="issue",
    )
    return service, owner, worker, order


def test_creator_or_assignee_scope_does_not_expand_to_unrelated_work(issued_review):
    service, owner, worker, order = issued_review
    project = service.get_project(order.project_id)
    unrelated = replace(order, id=str(uuid4()), created_by=str(uuid4()), assignee_id=str(uuid4()))
    service._projection(project.id).save_work_order(unrelated)
    assert service.work_orders(projects=(project,), assignee_ids=(), created_by_ids=(owner.principal.id,)) == (order,)
    assert service.work_orders(projects=(project,), assignee_ids=(order.assignee_id,), created_by_ids=(worker.id,)) == (order,)
    assert service.work_orders(projects=(project,), assignee_ids=(), created_by_ids=()) == ()
    assert service.work_orders(projects=(project,), assignee_ids=()) == ()


def test_report_persists_replays_and_cancel_closes_linked_review(issued_review):
    service, owner, worker, order = issued_review
    updated = service.report_work_progress(order, checked_frame_count=1, principal=worker, idempotency_key="progress")
    assert updated.checked_frame_count == 1 and updated.state is WorkOrderState.RUNNING
    assert service._projection(order.project_id).get_work_order(order.id) == updated
    assert service.report_work_progress(order, checked_frame_count=1, principal=worker, idempotency_key="progress") == updated
    with pytest.raises(ConcurrencyError):
        service.report_work_progress(order, checked_frame_count=2, principal=worker, idempotency_key="progress")
    with pytest.raises(ConcurrencyError):
        service.report_work_progress(order, checked_frame_count=2, principal=worker, idempotency_key="stale")
    with pytest.raises(AuthorizationError):
        service.report_work_progress(updated, checked_frame_count=2, principal=owner.principal, idempotency_key="wrong-actor")
    cancelled = service.cancel_work_order(updated, principal=owner.principal, idempotency_key="cancel")
    assert cancelled.state is WorkOrderState.CANCELLED and cancelled.checked_frame_count == 1
    assert service._projection(order.project_id).get_review_batch(order.related_batch_id).state.value == "cancelled"
    assert service.cancel_work_order(updated, principal=owner.principal, idempotency_key="cancel") == cancelled
    with pytest.raises(ValueError, match="закрыто"):
        service.report_work_progress(cancelled, checked_frame_count=2, principal=worker, idempotency_key="closed")


@pytest.mark.parametrize("count", [-1, 3, True, 1.5, None])
def test_checked_count_is_bounded_integer(issued_review, count):
    _service_value, _owner, _worker, order = issued_review
    with pytest.raises(DomainValidationError):
        order.report_checked_frames(count)


def test_legacy_order_defaults_and_closed_order_rejects_updates(issued_review):
    _service_value, _owner, _worker, order = issued_review
    payload = encode_model(order)
    del payload["checked_frame_count"]
    assert decode_model(type(order), payload).checked_frame_count == 0
    with pytest.raises(InvalidStateTransition):
        order.cancel().report_checked_frames(1)


def test_real_my_work_widgets_show_issuer_progress_and_cancel(issued_review, qtbot, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QCheckBox, QInputDialog, QMessageBox, QPushButton, QTableWidget

    service, owner, worker, order = issued_review
    controller = SimpleNamespace()
    worker_panel = _my_work_panel(service, SimpleNamespace(principal=worker), controller)
    qtbot.addWidget(worker_panel)
    worker_panel.show()
    monkeypatch.setattr(QInputDialog, "getInt", lambda *_args, **_kwargs: (1, True))
    progress_button = next(button for button in worker_panel.findChildren(QPushButton) if button.text() == "Указать прогресс")
    progress_button.click()
    assert service._projection(order.project_id).get_work_order(order.id).checked_frame_count == 1
    worker_panel.findChild(QCheckBox).setChecked(True)
    worker_table = worker_panel.findChild(QTableWidget)
    assert all(worker_table.isRowHidden(row) for row in range(worker_table.rowCount()))

    class Controller(SendSelectionReviewMixin):
        def _error(self, message):
            pytest.fail(message)

    issuer = Controller()
    issuer.service, issuer.session = service, owner
    panel = _my_work_panel(service, owner, issuer)
    issuer.shell = panel
    qtbot.addWidget(panel)
    panel.resize(1500, 500)
    panel.show()
    table = panel.findChild(QTableWidget)
    rows = [row for row in range(table.rowCount()) if table.item(row, 0).text() == "Исправление векторов"]
    assert len(rows) == 1
    row = rows[0]
    panel.findChild(QCheckBox).setChecked(True)
    assert not table.isRowHidden(row)
    assert "Проверено 1 из 2" in table.item(row, 6).text()
    buttons = table.cellWidget(row, 7).findChildren(QPushButton)
    assert "Указать прогресс" not in [button.text() for button in buttons]
    assert "Открыть" not in [button.text() for button in buttons]
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    next(button for button in buttons if button.text() == "Отменить").click()
    assert table.item(row, 4).text() == "Отменено"
    assert "Проверено 1 из 2" in table.item(row, 6).text()
    assert not table.cellWidget(row, 7).findChildren(QPushButton)
    qtbot.wait(50)
    assert panel.grab().save(str(tmp_path / "issuer-cancelled-progress.png"))
