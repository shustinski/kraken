from types import SimpleNamespace
from uuid import uuid4

import pytest

from kraken_hub.presentation.qt.parts.send_selection_review import SendSelectionReviewMixin
from kraken_hub.presentation.qt.parts.submit_agent_action import SubmitAgentActionMixin
from kraken_manager.domain.common import InvalidStateTransition
from kraken_manager.domain.planning import WorkItem, WorkPlan
from kraken_manager.infrastructure.planning_commands import list_plans, work_plan_choices
from tests.test_work_planning import app_context


def test_deleted_plan_is_hidden_but_history_and_snapshot_remain(tmp_path):
    plan, events, service, context = app_context(tmp_path)
    service.create(plan, **context)
    deleted = service.execute(plan.id, operation="delete", expected_revision=0, idempotency_key="delete", **context)
    assert deleted.deleted
    assert list_plans(events, plan.project_id) == ()
    assert work_plan_choices(events, plan.project_id) == ()
    assert service.load(plan.id) == deleted
    assert len(events.load_stream(service.stream_id(plan.id))) == 2
    from kraken_manager.application.work_plan_analytics import WorkPlanAnalytics

    history = events.load_stream(service.stream_id(plan.id))
    assert (
        WorkPlanAnalytics.report(history, project_id=plan.project_id, as_of=deleted.updated_at)["source_plan_revisions"]
        == {}
    )
    assert WorkPlanAnalytics.report(history, project_id=plan.project_id, as_of=plan.updated_at)[
        "source_plan_revisions"
    ] == {plan.id: 0}
    assert (
        service.execute(plan.id, operation="delete", expected_revision=0, idempotency_key="delete", **context)
        == deleted
    )
    with pytest.raises(InvalidStateTransition):
        deleted.add_item(WorkItem.create("Late edit"), expected_revision=deleted.revision)


@pytest.mark.parametrize("current_project", [None, "other-project"])
def test_open_http_order_uses_its_project_without_open_workspace(current_project):
    calls = []
    order = SimpleNamespace(
        launch_mode="http",
        destination="",
        transport="http",
        project_id="issued-project",
        kind=SimpleNamespace(value="train"),
        layer_id="layer",
        image_representation_id="image",
        vector_representation_id="",
        capability="dataset.model.train.v1",
        dataset_version_id="dataset",
        selection=SimpleNamespace(iter_coordinates=lambda: [SimpleNamespace(x=1, y=2)]),
    )
    controller = SimpleNamespace(
        _project_id=current_project,
        _workspace=None,
        session=SimpleNamespace(principal=object()),
        _error=lambda message: pytest.fail(message),
        _submit_agent_action=lambda **kw: calls.append(kw) or SimpleNamespace(id="job"),
        service=SimpleNamespace(mark_work_running=lambda *a, **kw: None),
    )
    SendSelectionReviewMixin.open_issued_work(controller, order)
    assert calls[0]["project_id"] == order.project_id
    assert controller._project_id == current_project


def test_submit_explicit_project_without_workspace():
    calls = []
    project = SimpleNamespace(id=str(uuid4()), frame_id_at=lambda x, y: "frame")
    job = SimpleNamespace(id="job")
    controller = SimpleNamespace(
        _project_id=None,
        _workspace=None,
        session=SimpleNamespace(principal=object()),
        agent_runtime=SimpleNamespace(interactive_registry=lambda capability: "registry"),
        service=SimpleNamespace(
            get_project=lambda identifier: project if identifier == project.id else None,
            is_remote_project=lambda identifier: True,
            submit_plugin_job=lambda **kw: calls.append(kw) or job,
        ),
        _run_remote_interactive_job=lambda *a, **kw: None,
    )
    result = SubmitAgentActionMixin._submit_agent_action_impl(
        controller,
        project_id=project.id,
        layer_id="layer",
        source_representation_id="source",
        capability="dataset.model.train.v1",
        parameters={"dataset_version_id": "dataset"},
        coordinates=((1, 2),),
        profile=None,
    )
    assert result == job
    assert calls[0]["project_id"] == project.id


def test_legacy_plan_snapshot_defaults_to_not_deleted():
    plan = WorkPlan.create(str(uuid4()), "Existing")
    payload = plan.to_dict()
    payload["plan"].pop("deleted", None)
    assert not WorkPlan.from_dict(payload).deleted


def test_deleting_linked_plan_requires_closing_it_first():
    from dataclasses import replace
    from kraken_manager.domain.common import DomainValidationError
    from kraken_manager.domain.planning import WorkPlanState

    plan = WorkPlan.create(str(uuid4()), "Issued")
    item = replace(WorkItem.create("Issued task"), work_order_ids=(str(uuid4()),))
    plan = plan.add_item(item, expected_revision=0)
    with pytest.raises(DomainValidationError, match="завершите или отмените"):
        plan.delete(expected_revision=plan.revision)
    cancelled = plan.transition(WorkPlanState.CANCELLED, expected_revision=plan.revision)
    deleted = cancelled.delete(expected_revision=cancelled.revision)
    assert deleted.items == cancelled.items


def test_deleted_work_link_does_not_restore_plan_to_dialog(qtbot):
    from tests.test_work_planning_dialog import create_dialog, create_plan_and_item, wait_done

    dialog, service = create_dialog(qtbot)
    create_plan_and_item(qtbot, dialog)
    plan = dialog.plan
    service.plans[plan.id] = plan.delete(expected_revision=plan.revision)
    dialog.open_work_item(plan.id, plan.items[0].id)
    wait_done(qtbot, dialog)
    assert "unavailable" in dialog.status.text()


def test_review_is_available_when_workspace_cif_list_is_stale(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QComboBox, QDialog
    from kraken_hub.presentation.qt.manager_app import DesktopController
    from kraken_manager.presentation.qt.pages import ProjectWorkspacePage
    from tests.test_work_orders import _project_with_frames, _service

    service = _service(tmp_path)
    owner, _, project, layer, images, _ = _project_with_frames(service, tmp_path / "source")
    controller = object.__new__(DesktopController)
    controller.shell = QDialog()
    qtbot.addWidget(controller.shell)
    controller.service, controller.session, controller._project_id = service, owner, str(project.id)
    workspace = ProjectWorkspacePage()
    qtbot.addWidget(workspace)
    workspace._selected_layer_id = str(layer.id)
    workspace.image_representation_combo.addItem("Images", str(images.id))
    controller._workspace = workspace
    observed = []

    def inspect(dialog):
        observed.extend(box.findData("vector_review") >= 0 for box in dialog.findChildren(QComboBox))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect)
    controller.issue_work_dialog(coordinates=((1, 1), (2, 1)))
    assert any(observed), "Freshly created CIF must be offered without reopening the layer"


def test_delete_plan_button_removes_plan_and_reopen_keeps_it_hidden(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from kraken_hub.presentation.qt.work_planning_dialog import WorkPlanningDialog
    from tests.test_work_planning_dialog import click, wait_done
    from tests.test_work_planning_integration import setup_project

    service, principal, project, _, _ = setup_project(tmp_path)
    plan = service.create_work_plan(
        project_id=project.id, title="Delete me", principal=principal, idempotency_key="plan"
    )
    dialog = WorkPlanningDialog(service, principal, project.id)
    qtbot.addWidget(dialog)
    dialog.show()
    wait_done(qtbot, dialog)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    click(qtbot, dialog, dialog.delete_button)
    assert dialog.plans.count() == 0
    assert service.list_work_plans(project.id) == ()
    assert service.get_work_plan(project.id, plan.id).deleted
    dialog.refresh()
    wait_done(qtbot, dialog)
    assert dialog.plans.count() == 0


def test_review_creation_loads_528_frame_versions_in_one_batch(monkeypatch):
    from datetime import UTC, datetime
    from kraken_manager.domain.project import RepresentationKind
    from kraken_server.persistent_services_parts import create_review_batch as module
    from kraken_server.services import CommandContext

    project_id, layer_id, image_id, vector_id, performer_id = (str(uuid4()) for _ in range(5))
    layer = SimpleNamespace(id=layer_id, project_id=project_id)
    image = SimpleNamespace(id=image_id, layer_id=layer_id, kind=RepresentationKind.IMAGE)
    vector = SimpleNamespace(
        id=vector_id,
        layer_id=layer_id,
        kind=RepresentationKind.VECTOR,
        source_image_representation_id=image_id,
        active=True,
        created_at=datetime.now(UTC),
    )
    loads = []

    def batch(series_ids):
        ids = tuple(series_ids)
        loads.append(ids)
        return {identifier: SimpleNamespace(id=str(uuid4()), sha256="a" * 64) for identifier in ids}

    def no_single_reads(*args):
        pytest.fail("Review setup must not perform per-frame version reads")

    def propagate(error):
        raise error

    owner = SimpleNamespace(
        projections=SimpleNamespace(
            get_project=lambda identifier: SimpleNamespace(id=project_id),
            get_layer=lambda identifier: layer,
            get_representation=lambda identifier: image if identifier == image_id else vector,
            list_representations=lambda *a, **kw: [vector],
            list_active_artifact_versions=batch,
            get_active_artifact_version=no_single_reads,
        ),
        _create_review_batch=lambda command: {"items": command.items},
        _application_context=lambda context: context,
        _require_revision=lambda context: 0,
        _translate_lifecycle_error=propagate,
    )
    monkeypatch.setattr(module, "encode_model", lambda result: result)
    result = module.CreateReviewBatchMixin.create_review_batch(
        owner,
        project_id,
        {
            "layer_id": layer_id,
            "image_representation_id": image_id,
            "vector_representation_id": vector_id,
            "coordinates": [[x, 1] for x in range(1, 529)],
            "assignee_id": performer_id,
        },
        CommandContext(str(uuid4()), "review", 0),
    )
    assert len(result["items"]) == 528
    assert len(loads) == 1 and len(loads[0]) == 1056
