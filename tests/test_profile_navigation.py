"""Profile links select their actual project/layer without running work."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from test_hub_project_tabs import _create_project, _item
from test_hub_project_tabs import environment as environment, qapp as qapp


def test_profile_layer_switches_from_another_open_project(environment, tmp_path):
    from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

    controller, shell, service, session = environment
    target = _create_project(service, session, "Target", tmp_path)
    other = _create_project(service, session, "Other", tmp_path)
    layer = service.list_layers(target.id)[-1]
    controller.open_project(_item(target))
    controller.open_project(_item(other))
    assert open_profile_target(
        controller,
        {
            "project_id": str(target.id),
            "layer_id": str(layer.id),
            "target_kind": "layer",
        },
    )
    assert shell.current_project_id() == str(target.id)
    workspace = controller._workspace
    assert workspace._selected_layer_id == str(layer.id)
    assert str(workspace.layer_tabs.tabData(workspace.layer_tabs.currentIndex())) == str(layer.id)


@pytest.mark.parametrize(
    "kind,method",
    [
        ("work_order", "work_orders"),
        ("job", "plugin_jobs"),
        ("review_batch", "review_batches"),
    ],
)
def test_profile_exact_work_detail_is_read_only(environment, tmp_path, monkeypatch, kind, method):
    from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

    controller, shell, service, session = environment
    project = _create_project(service, session, "Target", tmp_path)
    layer = service.list_layers(project.id)[-1]
    now = datetime.now(timezone.utc)
    target = SimpleNamespace(
        id="target-work",
        project_id=project.id,
        layer_id=layer.id,
        kind=SimpleNamespace(title="Проверка векторов"),
        state=SimpleNamespace(value="completed"),
        instructions="Инструкция выбранной работы",
        created_at=now,
        updated_at=now,
        due_at=None,
        frame_count=3,
        items=(1, 2, 3),
        progress=1.0,
        error=None,
        capability="frames.vectorize.v1",
    )
    wrong = SimpleNamespace(**{**vars(target), "id": "other-work", "instructions": "Другая работа"})
    read = Mock(return_value=(wrong, target))
    monkeypatch.setattr(service, method, read)
    display = Mock()
    monkeypatch.setattr(controller, "_open_properties", display)
    launch = Mock(side_effect=AssertionError("Navigation must not start work"))
    monkeypatch.setattr(controller, "open_issued_work", launch)
    before = tuple(service.history(project.id))
    assert open_profile_target(
        controller,
        {
            "project_id": str(project.id),
            "target_id": target.id,
            "target_kind": kind,
        },
    )
    read.assert_called_once_with(projects=(project,))
    assert shell.current_project_id() == str(project.id)
    assert controller._workspace._selected_layer_id == str(layer.id)
    snapshot = display.call_args.args[0]
    properties = dict(snapshot.properties)
    if kind != "job":
        assert properties["Инструкции"] == target.instructions
    else:
        assert properties["Прогресс"] == "100 %"
    assert snapshot.object_kind == kind
    assert snapshot.actions == ()
    launch.assert_not_called()
    assert tuple(service.history(project.id)) == before


def test_project_navigation_does_not_prompt_to_create_storage(environment, tmp_path, monkeypatch):
    from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

    controller, shell, service, session = environment
    project = _create_project(service, session, "Target", tmp_path)
    monkeypatch.setattr(service, "project_workspace", lambda _id: None)
    setup = Mock(side_effect=AssertionError("Navigation must not configure storage"))
    monkeypatch.setattr(controller, "_setup_project_workspace", setup)
    assert open_profile_target(controller, {"project_id": str(project.id), "target_kind": "project"})
    assert shell.current_project_id() == str(project.id)
    setup.assert_not_called()


def test_job_card_renders_for_exact_current_record(environment, tmp_path, monkeypatch, qapp):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtGui import QFont, QFontDatabase
    from kraken_manager.presentation.qt import ObjectPropertiesDialog
    from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

    controller, shell, service, session = environment
    project = _create_project(service, session, "Проект проверки", tmp_path)
    layer = service.list_layers(project.id)[-1]
    now = datetime.now(timezone.utc)
    job = SimpleNamespace(
        id="exact-job",
        project_id=project.id,
        layer_id=layer.id,
        state=SimpleNamespace(value="failed"),
        created_at=now,
        updated_at=now,
        progress=0.42,
        error="Ошибка выбранного задания",
        capability="frames.vectorize.v1",
    )
    monkeypatch.setattr(service, "plugin_jobs", lambda **_: (job,))
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    if font_path.exists():
        QFontDatabase.addApplicationFont(str(font_path))
        qapp.setFont(QFont("Segoe UI", 10))
    shell.resize(1250, 850)
    shell.show()
    captured = []

    def capture():
        dialog = next(
            widget
            for widget in qapp.topLevelWidgets()
            if isinstance(widget, ObjectPropertiesDialog) and widget.isVisible()
        )
        path = Path(".omo/evidence/profile-navigation/exact-job-card.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        captured.append((dialog.windowTitle(), path, dialog.grab().save(str(path))))
        dialog.accept()

    QTimer.singleShot(250, capture)
    assert open_profile_target(
        controller,
        {
            "project_id": str(project.id),
            "layer_id": "stale-layer",
            "target_kind": "job",
            "target_id": job.id,
        },
    )
    assert controller._workspace._selected_layer_id == str(layer.id)
    assert captured and captured[0][0] == "Свойства: Векторизация изображений"
    assert captured[0][2] and captured[0][1].stat().st_size > 0


def test_department_task_keeps_project_and_uses_exact_reference(environment, monkeypatch):
    from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

    controller, _, service, _ = environment
    monkeypatch.setattr(service, "remote", SimpleNamespace(department_get_task=lambda _: None), raising=False)
    opened = Mock()
    monkeypatch.setattr(controller, "_error", Mock())
    monkeypatch.setattr(controller, "open_department_task_reference", opened)
    previous_project = controller._project_id
    target_id = str(uuid4())
    assert open_profile_target(controller, {"target_kind": "department_task", "target_id": target_id})
    assert opened.call_args.args[0].item_id == target_id
    assert controller._project_id == previous_project


@pytest.mark.parametrize("exists", [True, False])
def test_planned_work_selects_project_and_exact_item(environment, tmp_path, monkeypatch, exists):
    from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

    controller, shell, service, session = environment
    project = _create_project(service, session, "Target", tmp_path)
    plan_id, item_id = str(uuid4()), str(uuid4())
    plan = SimpleNamespace(items=(SimpleNamespace(id=item_id),)) if exists else None
    monkeypatch.setattr(service, "get_work_plan", lambda *_: plan)
    opened, error = Mock(), Mock()
    monkeypatch.setattr(controller, "open_work_planning", opened)
    monkeypatch.setattr(controller, "_error", error)
    assert (
        open_profile_target(
            controller,
            {
                "project_id": str(project.id),
                "target_kind": "planned_work",
                "plan_id": plan_id,
                "target_id": item_id,
            },
        )
        is exists
    )
    if exists:
        reference = opened.call_args.kwargs["reference"]
        assert (reference.project_id, reference.plan_id, reference.item_id) == (str(project.id), plan_id, item_id)
        assert shell.current_project_id() == str(project.id)
    else:
        opened.assert_not_called()
        error.assert_called_once()


@pytest.mark.parametrize(
    "row",
    [
        {"project_id": "missing", "target_kind": "project"},
        {"target_kind": "project"},
        {"project_id": "target", "target_kind": "work_order", "target_id": "missing"},
        {"project_id": "target", "target_kind": "layer", "layer_id": "missing"},
        {"project_id": "target", "target_kind": "unsupported"},
    ],
)
def test_unavailable_target_reports_error_without_opening_wrong_item(environment, tmp_path, monkeypatch, row):
    from kraken_hub.presentation.qt.parts.profile_navigation import open_profile_target

    controller, _, service, session = environment
    project = _create_project(service, session, "Target", tmp_path)
    row = dict(row)
    if row.get("project_id") == "target":
        row["project_id"] = str(project.id)
    error = Mock()
    display = Mock()
    monkeypatch.setattr(controller, "_error", error)
    monkeypatch.setattr(controller, "_open_properties", display)
    assert not open_profile_target(controller, row)
    error.assert_called_once()
    display.assert_not_called()
