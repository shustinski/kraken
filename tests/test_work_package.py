"""Work-package exports are scoped, readable, and atomically published."""

from dataclasses import replace
from datetime import UTC, datetime
import json
from zipfile import ZipFile

import pytest

from kraken_manager.domain.common import DomainValidationError, new_uuid
from kraken_manager.domain.planning import (
    AcceptanceCriterion,
    ProjectMilestone,
    WorkAssignment,
    WorkDependency,
    WorkEstimate,
    WorkItem,
    WorkItemState,
    WorkPlan,
    WorkProgress,
    WorkScope,
)
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.reports.work_package import write_work_package


@pytest.fixture
def plan():
    now = datetime(2026, 12, 6, tzinfo=UTC)
    performer, layer, frame, version, reviewer = (new_uuid() for _ in range(5))
    prerequisite = WorkItem.create("Prepare")
    selected = WorkItem.create(
        "Inspect traces",
        description="Compare the marked region\nRecord the result",
        scope=WorkScope(layer_ids=(layer,), frame_ids=(frame,), region=(1, 2, 3, 4), coordinate_system="pixels"),
        assignment=WorkAssignment(performer),
        estimate=WorkEstimate(2.5, now, now),
        criteria=(AcceptanceCriterion(new_uuid(), "No missing traces"),),
    )
    accepted = WorkItem.create(
        "Accepted result",
        state=WorkItemState.ACCEPTED,
        assignment=WorkAssignment(performer),
        attempt=1,
        progress=WorkProgress(1, 2, now, now),
        criteria=(AcceptanceCriterion(new_uuid(), "Image checked", True, True, (version,), reviewer),),
    )
    unrelated = WorkItem.create("Unselected private description", description="must not be exported")
    value = WorkPlan.create(new_uuid(), "December plan", at=now)
    return replace(
        value,
        items=(prerequisite, selected, accepted, unrelated),
        dependencies=(WorkDependency(prerequisite.id, selected.id),),
        milestones=(ProjectMilestone(new_uuid(), "Release", (selected.id, accepted.id), now),),
    )


def test_selected_package_contains_complete_task_and_named_external_references(tmp_path, plan):
    selected = plan.items[1]
    output = write_work_package(
        tmp_path / "selected.zip",
        plan,
        item_ids=(selected.id,),
        project_name="Chip A",
        performer_names={selected.assignment.performer_id: "Alex"},
        layer_names={selected.scope.layer_ids[0]: "Metal 1"},
    )
    with ZipFile(output) as archive:
        assert set(archive.namelist()) == {"README.txt", "work-package.json", "tasks.txt"}
        assert archive.testzip() is None
        manifest = json.loads(archive.read("work-package.json"))
        readable = archive.read("tasks.txt").decode("utf-8")
        assert "reference-only" in archive.read("README.txt").decode("utf-8")
    assert manifest["project"] == {"id": plan.project_id, "name": "Chip A"}
    assert manifest["plan"]["revision"] == plan.revision
    assert len(manifest["items"]) == 1
    task = manifest["items"][0]
    assert task["id"] == selected.id
    assert task["link"] == str(WorkReference(plan.project_id, plan.id, selected.id))
    assert task["description"] == selected.description
    assert task["scope"]["region"] == [1, 2, 3, 4]
    assert task["estimate"]["effort_hours"] == 2.5
    assert task["estimate"]["planned_finish"] == selected.estimate.planned_finish.isoformat()
    assert task["criteria"][0]["description"] == "No missing traces"
    assert task["performer_name"] == "Alex"
    assert manifest["dependencies"] == [{"predecessor_id": plan.items[0].id, "successor_id": selected.id}]
    assert manifest["milestones"][0]["item_ids"] == [selected.id, plan.items[2].id]
    assert {item["id"] for item in manifest["related_items"]} == {plan.items[0].id, plan.items[2].id}
    assert "Chip A" in readable and "Alex" in readable and "Metal 1" in readable
    assert "No missing traces" in readable and "Release" in readable and "Prepare" in readable
    assert "must not be exported" not in json.dumps(manifest)
    assert "Unselected private description" not in readable


def test_all_tasks_export_records_exact_immutable_evidence_ids(tmp_path, plan):
    output = write_work_package(tmp_path / "all.zip", plan)
    with ZipFile(output) as archive:
        manifest = json.loads(archive.read("work-package.json"))
        readable = archive.read("tasks.txt").decode("utf-8")
    assert [item["id"] for item in manifest["items"]] == [item.id for item in plan.items]
    accepted = plan.items[2]
    assert manifest["evidence"]["mode"] == "reference-only"
    assert manifest["evidence"]["files_included"] is False
    assert manifest["evidence"]["version_ids"] == list(accepted.criteria[0].evidence_version_ids)
    assert accepted.criteria[0].evidence_version_ids[0] in readable
    assert "Файлы доступны в Kraken" in readable


@pytest.mark.parametrize("selection", [(), ("unknown",), ("duplicate", "duplicate")])
def test_invalid_selection_does_not_replace_existing_destination(tmp_path, plan, selection):
    if selection == ("unknown",):
        selection = (new_uuid(),)
    elif selection == ("duplicate", "duplicate"):
        selection = (plan.items[0].id, plan.items[0].id)
    output = tmp_path / "existing.zip"
    output.write_bytes(b"previous export")
    with pytest.raises(DomainValidationError):
        write_work_package(output, plan, item_ids=selection)
    assert output.read_bytes() == b"previous export"
    assert list(tmp_path.iterdir()) == [output]


def test_publication_failure_preserves_original_and_cleans_staging(tmp_path, plan, monkeypatch):
    from kraken_manager.infrastructure.filesystem import _atomic

    output = tmp_path / "existing.zip"
    output.write_bytes(b"previous export")

    def fail_publish(*args, **kwargs):
        raise PermissionError("injected publication failure")

    monkeypatch.setattr(_atomic, "replace_atomic_with_retry", fail_publish)
    with pytest.raises(PermissionError, match="injected publication failure"):
        write_work_package(output, plan)
    assert output.read_bytes() == b"previous export"
    assert list(tmp_path.iterdir()) == [output]


def test_empty_plan_and_wrong_extension_fail_without_creating_files(tmp_path, plan):
    empty = WorkPlan.create(plan.project_id, "Empty")
    with pytest.raises(DomainValidationError):
        write_work_package(tmp_path / "empty.zip", empty)
    with pytest.raises(DomainValidationError):
        write_work_package(tmp_path / "wrong.txt", plan)
    assert not list(tmp_path.iterdir())


def test_archive_names_never_use_user_task_titles(tmp_path, plan):
    malicious = replace(plan.items[1], title="../../outside.txt", description="=SUM(A1:A9)")
    plan = replace(plan, items=tuple(malicious if item.id == malicious.id else item for item in plan.items))
    output = write_work_package(tmp_path / "safe.zip", plan, item_ids=(malicious.id,))
    with ZipFile(output) as archive:
        assert all("/" not in name and "\\" not in name for name in archive.namelist())
        assert json.loads(archive.read("work-package.json"))["items"][0]["description"] == "=SUM(A1:A9)"
