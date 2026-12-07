from dataclasses import replace
from datetime import UTC, datetime
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest
from PyQt6.QtWidgets import QPushButton

from kraken_hub.presentation.qt.parts.my_work_panel import _my_work_panel
from kraken_manager.domain.identity import Permission
from kraken_manager.domain.planning import WorkItem, WorkPlan, WorkPlanState


def uid():
    return str(uuid4())


class IntakeService:
    def __init__(self, state="failed", allowed=True):
        self.project = SimpleNamespace(id=uid(), name="Project")
        self.job = SimpleNamespace(
            id=uid(),
            project_id=self.project.id,
            layer_id=uid(),
            state=SimpleNamespace(value=state),
            updated_at=datetime.now(UTC),
            progress=0,
            error="secret-token /private/path traceback",
        )
        self.allowed = allowed
        self.plans = [WorkPlan.create(self.project.id, "Recovery")]
        self.calls = []
        self.replies = {}
        self.lose_reply = False
        self.gate = None

    def list_projects(self, **kwargs):
        return (self.project,)

    def list_layers(self, *args, **kwargs):
        return (SimpleNamespace(id=self.job.layer_id, name="Metal"),)

    def list_performers(self, **kwargs):
        return ()

    def project_permissions(self, project_id, principal):
        assert project_id == self.project.id
        return {Permission.ASSIGN_WORK} if self.allowed else set()

    def review_batches(self, **kwargs):
        return ()

    def plugin_jobs(self, **kwargs):
        return (self.job,)

    def list_work_plans(self, project_id):
        assert project_id == self.project.id
        return tuple(self.plans)

    def mutate_work_plan(self, **command):
        self.calls.append(command)
        if self.gate is not None:
            assert self.gate.wait(5)
        key = command["idempotency_key"]
        if key in self.replies:
            return self.replies[key]
        assert command["operation"] == "add_failed_job"
        assert command["arguments"]["job_id"] == self.job.id
        index = next(i for i, plan in enumerate(self.plans) if plan.id == command["plan_id"])
        plan = self.plans[index]
        item = WorkItem(
            id=uid(),
            title=command["arguments"]["title"],
            kind="defect",
            plugin_job_ids=(self.job.id,),
        )
        changed = plan.add_item(item, expected_revision=command["expected_revision"])
        self.plans[index] = changed
        self.replies[key] = changed
        if self.lose_reply:
            self.lose_reply = False
            raise ConnectionError("Reply lost")
        return changed


def panel(qtbot, service):
    controller = SimpleNamespace(_background_workers=set(), opened=[])
    controller.open_work_planning = lambda *, reference: controller.opened.append(reference)
    widget = _my_work_panel(service, SimpleNamespace(principal=SimpleNamespace(id=uid())), controller)
    qtbot.addWidget(widget)
    widget.show()
    return widget, controller


def intake(qtbot, service):
    widget, controller = panel(qtbot, service)
    button = next(b for b in widget.findChildren(QPushButton) if b.text() == "Создать задачу по сбою…")
    button.click()
    from kraken_hub.presentation.qt.failed_job_intake import FailedJobIntakeDialog

    dialog = widget.findChild(FailedJobIntakeDialog)
    assert dialog is not None
    qtbot.waitUntil(lambda: dialog._worker is None)
    return dialog, controller


@pytest.mark.parametrize(
    "state,allowed,visible",
    [
        ("failed", True, True),
        ("recovery_required", True, True),
        ("running", True, False),
        ("succeeded", True, False),
        ("failed", False, False),
    ],
)
def test_entry_requires_failed_job_and_assign_permission(qtbot, state, allowed, visible):
    widget, _ = panel(qtbot, IntakeService(state, allowed))
    assert any(b.text() == "Создать задачу по сбою…" for b in widget.findChildren(QPushButton)) is visible


def test_selected_plan_exact_job_safe_title_and_open_created_item(qtbot):
    service = IntakeService()
    selected = WorkPlan.create(service.project.id, "Second plan")
    service.plans.append(selected)
    dialog, controller = intake(qtbot, service)
    assert service.job.error not in dialog.title.text()
    dialog.plans.setCurrentIndex(1)
    dialog.title.setText("Проверить сбой расчёта")
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert len(service.calls) == 1
    assert service.calls[0]["arguments"] == {"job_id": service.job.id, "title": "Проверить сбой расчёта"}
    assert service.calls[0]["plan_id"] == selected.id
    item = service.plans[1].items[0]
    assert item.plugin_job_ids == (service.job.id,)
    assert not service.plans[0].items
    assert not dialog.create_button.isEnabled()
    dialog.open_button.click()
    assert controller.opened[0].item_id == item.id
    assert controller.opened[0].plan_id == selected.id
    assert not controller._background_workers


def test_existing_linked_failure_opens_without_creating_another_task(qtbot):
    service = IntakeService()
    item = WorkItem(id=uid(), title="Already tracked", plugin_job_ids=(service.job.id,))
    service.plans[0] = service.plans[0].add_item(item, expected_revision=0)
    dialog, controller = intake(qtbot, service)
    assert not dialog.create_button.isEnabled()
    assert dialog.open_button.isEnabled()
    dialog.open_button.click()
    assert controller.opened[0].item_id == item.id
    assert not service.calls


def test_lost_reply_retry_preserves_key_revision_and_prevents_duplicate(qtbot):
    service = IntakeService()
    service.lose_reply = True
    dialog, controller = intake(qtbot, service)
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert "Reply lost" in dialog.status.text()
    dialog.reload_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert len(service.calls) == 2
    assert service.calls[0] == service.calls[1]
    assert len(service.plans[0].items) == 1
    assert dialog.open_button.isEnabled()
    assert not controller._background_workers


def test_reopening_same_job_keeps_pending_request(qtbot):
    service = IntakeService()
    service.lose_reply = True
    dialog, _ = intake(qtbot, service)
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    dialog.reject()
    widget = dialog.parentWidget()
    button = next(b for b in widget.findChildren(QPushButton) if b.text() == "Создать задачу по сбою…")
    button.click()
    assert dialog.isVisible()
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert service.calls[0] == service.calls[1]
    assert len(service.plans[0].items) == 1


def test_busy_dialog_blocks_duplicate_and_close(qtbot):
    service = IntakeService()
    dialog, controller = intake(qtbot, service)
    service.gate = Event()
    try:
        dialog.create_button.click()
        dialog.create_button.click()
        dialog.reject()
        dialog.close()
        assert dialog.isVisible()
        assert not dialog.create_button.isEnabled()
        assert controller._background_workers
    finally:
        service.gate.set()
        qtbot.waitUntil(lambda: dialog._worker is None)
    assert len(service.calls) == 1


def test_permission_revoked_before_confirmation_cannot_mutate(qtbot):
    service = IntakeService()
    dialog, _ = intake(qtbot, service)
    service.allowed = False
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert not service.calls
    assert dialog.status.text()


def test_revision_conflict_can_be_corrected_by_reloading_plans(qtbot):
    service = IntakeService()
    dialog, _ = intake(qtbot, service)
    plan = service.plans[0]
    service.plans[0] = plan.add_item(WorkItem(id=uid(), title="Concurrent work"), expected_revision=plan.revision)
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert not dialog.open_button.isEnabled()
    dialog.reload_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    dialog.create_button.click()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert dialog.open_button.isEnabled()
    assert service.calls[0]["idempotency_key"] != service.calls[1]["idempotency_key"]
    assert len(service.plans[0].items) == 2


def test_no_available_plan_or_empty_title_cannot_submit(qtbot):
    service = IntakeService()
    service.plans = [replace(service.plans[0], state=WorkPlanState.CANCELLED)]
    dialog, _ = intake(qtbot, service)
    assert dialog.plans.count() == 0
    assert not dialog.create_button.isEnabled()
    assert not service.calls

    other, _ = intake(qtbot, IntakeService())
    other.title.setText("  ")
    assert not other.create_button.isEnabled()
