"""A card delegates only its own frame issuance to its assigned performer."""

from pathlib import Path

import pytest

from kraken_manager.application.errors import AuthorizationError, ConcurrencyError, ConflictError
from kraken_manager.domain.common import DomainValidationError
from kraken_manager.domain.identity import Performer, Principal
from kraken_manager.domain.planning import WorkPlan
from kraken_manager.domain.work_reference import WorkReference
from tests.test_work_orders import _project_with_frames, _service


@pytest.fixture
def planned(tmp_path):
    service = _service(tmp_path)
    owner, recipient, project, layer, images, vectors = _project_with_frames(service, tmp_path / "source")
    actor = Principal.local(subject="assigned", display_name="Assigned")
    service.identities.save(actor)
    assigned = service.performers.create(Performer.create(name="Assigned", color="#abcdef", principal_id=actor.id))
    plan = service.create_work_plan(project_id=project.id, title="Plan", principal=owner.principal, idempotency_key="p")
    plan = service.mutate_work_plan(
        project_id=project.id,
        plan_id=plan.id,
        principal=owner.principal,
        expected_revision=plan.revision,
        operation="add_item",
        idempotency_key="i",
        arguments={
            "item": {
                "title": "Frame 2",
                "assignment": {"performer_id": assigned.id},
                "scope": {"layer_ids": [layer.id], "frame_coordinates": [[2, 1]]},
            }
        },
    )
    destination = tmp_path / "usb"
    destination.mkdir()
    request = dict(
        principal=actor,
        project_id=project.id,
        layer_id=layer.id,
        kind="stitch",
        placement="external",
        assignee_id=recipient.id,
        coordinates=((2, 1),),
        image_representation_id=images.id,
        vector_representation_id=vectors.id,
        destination_parent=destination,
        idempotency_key="planned-issue",
        work_reference=WorkReference(project.id, plan.id, plan.items[0].id),
    )
    return service, request


@pytest.mark.parametrize("kind", ["stitch", "vector_review", "vectorize"])
def test_assigned_performer_issues_card_to_another_recipient_and_retries(planned, kind):
    service, request = planned
    request["kind"] = kind
    if kind == "vectorize":
        request["vector_representation_id"] = ""
    order = service.issue_work(**request)
    assert order.assignee_id == request["assignee_id"]
    assert order.created_by == request["principal"].id
    assert Path(order.destination).is_dir()
    assert service.issue_work(**request).id == order.id
    assert len(list(request["destination_parent"].iterdir())) == 1
    ref = request["work_reference"]
    assert service.get_work_plan(ref.project_id, ref.plan_id).item(ref.item_id).work_order_ids == (order.id,)
    with pytest.raises(ConflictError, match="уже выданы"):
        service.issue_work(**(request | {"idempotency_key": "another"}))
    with pytest.raises(ConcurrencyError):
        service.issue_work(**(request | {"instructions": "another command"}))


def test_scoped_permission_rejects_other_frames_actor_and_unscoped_issue(planned):
    service, request = planned
    with pytest.raises(DomainValidationError):
        service.issue_work(**(request | {"coordinates": ((1, 1),)}))
    with pytest.raises(AuthorizationError):
        service.issue_work(**(request | {"principal": Principal.local(subject="other", display_name="Other")}))
    with pytest.raises(ValueError, match="прав"):
        service.issue_work(**(request | {"work_reference": None}))
    assert list(request["destination_parent"].iterdir()) == []


def test_interrupted_review_registration_reuses_verified_usb_package(planned, monkeypatch):
    service, request = planned
    request["kind"] = "vector_review"
    with monkeypatch.context() as patch:

        def interrupt(*args, **kwargs):
            raise RuntimeError("interrupted before registration")

        patch.setattr(service, "_record_work_order", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            service.issue_work(**request)
    (directory,) = request["destination_parent"].iterdir()
    assert Path(service.issue_work(**request).destination) == directory
    assert list(request["destination_parent"].iterdir()) == [directory]


def test_named_responsible_can_issue_and_loses_access_when_cleared(planned):
    service, request = planned
    reference = request["work_reference"]
    plan = service.get_work_plan(reference.project_id, reference.plan_id)
    snapshot = plan.to_dict()
    del snapshot["plan"]["items"][0]["responsible"]
    assert WorkPlan.from_dict(snapshot) == plan
    owner = next(principal for principal in service.identities.list() if principal.subject == "owner")
    responsible = Principal.local(subject="responsible", display_name="Responsible")
    service.identities.save(responsible)
    performer = service.performers.create(
        Performer.create(
            name=responsible.display_name,
            color="#abcdef",
            principal_id=responsible.id,
        )
    )

    def revise(plan, actor, value, key):
        return service.mutate_work_plan(
            project_id=reference.project_id,
            plan_id=plan.id,
            principal=actor,
            expected_revision=plan.revision,
            operation="revise_item",
            idempotency_key=key,
            arguments={"item_id": reference.item_id, "responsible": value},
        )

    with pytest.raises(AuthorizationError):
        revise(plan, responsible, {"performer_id": performer.id}, "self")
    plan = revise(plan, owner, {"performer_id": performer.id}, "set")
    assert plan.item(reference.item_id).responsible.principal_id == responsible.id
    plan = revise(plan, owner, None, "clear")
    with pytest.raises(AuthorizationError):
        service.issue_work(**(request | {"principal": responsible}))
    revise(plan, owner, {"performer_id": performer.id}, "restore")
    order = service.issue_work(**(request | {"principal": responsible}))
    assert order.created_by == responsible.id


def test_failed_file_job_registration_rolls_back_order_link_and_package(planned, monkeypatch):
    from kraken_manager.infrastructure.work_package import WorkPackagePluginGateway

    service, request = planned
    request["kind"] = "vectorize"
    with monkeypatch.context() as patch:

        def unavailable(self, manifest):
            raise RuntimeError("file job verification failed")

        patch.setattr(WorkPackagePluginGateway, "submit", unavailable)
        with pytest.raises(RuntimeError, match="file job verification failed"):
            service.issue_work(**request)
    ref = request["work_reference"]
    assert not service.get_work_plan(ref.project_id, ref.plan_id).item(ref.item_id).work_order_ids
    assert not list(request["destination_parent"].iterdir())
    assert service._work_order_for_key(ref.project_id, request["idempotency_key"]) is None
    order = service.issue_work(**request)
    assert service._projection(ref.project_id).get_plugin_job(order.related_job_id) is not None


def test_concurrent_card_issuers_leave_one_package_and_order(planned):
    from concurrent.futures import ThreadPoolExecutor

    service, request = planned

    def issue(kind):
        try:
            return service.issue_work(**(request | {"kind": kind, "idempotency_key": kind})).id
        except ConflictError:
            return None

    with ThreadPoolExecutor(2) as pool:
        winners = [identifier for identifier in pool.map(issue, ("stitch", "vector_review")) if identifier]
    assert len(winners) == len(list(request["destination_parent"].iterdir())) == 1
    ref = request["work_reference"]
    assert service.get_work_plan(ref.project_id, ref.plan_id).item(ref.item_id).work_order_ids == tuple(winners)
