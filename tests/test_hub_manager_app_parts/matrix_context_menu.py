"""test_hub_manager_app: test matrix context menu."""

from __future__ import annotations
from types import SimpleNamespace
import pytest
from PyQt6.QtWidgets import (
    QWidget,
)
from kraken_core.frame_matrix.qt import FrameContext, FrameRect
from kraken_hub.presentation.qt.layer_matrix import LayerFrameMatrixWidget
from kraken_hub.presentation.qt.manager_app import (
    DesktopController,
)
from kraken_manager.domain.identity import Permission
from kraken_manager.presentation.qt import (
    FrameSelection,
)


def _titles(controller, selection: FrameSelection) -> tuple[str, ...]:
    matrix = LayerFrameMatrixWidget(4, 4)
    matrix.set_action_host(controller)
    context = FrameContext(2, 3, matrix.cell_data(2, 3), selection)
    return tuple(title for _action, title in matrix.visible_frame_actions(context))


def test_matrix_context_menu_exports_and_opens_vector_properties(qapp) -> None:
    controller = object.__new__(DesktopController)
    controller.shell = QWidget()
    series = SimpleNamespace(name="frame.cif", representation_id="vector-1")
    version = SimpleNamespace(filename="frame.cif")
    controller._active_frame_files = lambda _x, _y, *, representation_combo=None: (("CIF", series, version),)
    controller._workspace = SimpleNamespace(
        vector_representation_combo=SimpleNamespace(currentData=lambda: "vector-1"),
    )
    exported = []
    opened = []
    controller._export_selected_frame_files = exported.append
    controller._show_frame_file_properties = lambda *values: opened.append(values)
    context = SimpleNamespace(
        x=2,
        y=3,
        selection=FrameSelection.single(2, 3),
    )

    assert "Свойства вектора…" in _titles(controller, context.selection)
    controller._on_matrix_frame_action("export_files", context)
    assert exported == [context]

    controller._on_matrix_frame_action("vector_properties", context)
    assert opened == [("CIF", series, version)]


def test_matrix_context_menu_hides_properties_for_multiple_frames(qapp) -> None:
    controller = object.__new__(DesktopController)
    controller.shell = QWidget()
    controller._project_id = "project-1"
    controller._workspace = SimpleNamespace(
        vector_representation_combo=SimpleNamespace(currentData=lambda: "vector-1"),
    )
    controller._has_permission = lambda _permission: False
    controller._active_frame_files = lambda _x, _y: pytest.fail(
        "properties must not inspect one frame when several frames are selected"
    )

    labels = _titles(controller, FrameSelection((FrameRect(2, 3, 3, 3),)))

    assert "Свойства вектора…" not in labels
    assert "Свойства кадра…" not in labels


def test_matrix_context_menu_opens_work_for_selection(qapp) -> None:
    controller = object.__new__(DesktopController)
    controller.shell = QWidget()
    controller._project_id = "project-1"
    controller._active_frame_files = lambda _x, _y: ()
    controller._has_permission = lambda permission: permission is Permission.ASSIGN_WORK
    requested = []
    controller._create_work_for_matrix_selection = requested.append
    context = SimpleNamespace(
        x=2,
        y=3,
        selection=FrameSelection.single(2, 3),
    )

    assert "Создать работу по кадрам…" in _titles(controller, context.selection)
    controller._on_matrix_frame_action("create_work", context)

    assert requested == [context]


def test_matrix_context_menu_opens_selected_frames_in_contour(qapp) -> None:
    controller = object.__new__(DesktopController)
    selected = []
    controller._open_selected_frames_in_contour = selected.append
    context = SimpleNamespace(selection=FrameSelection((FrameRect(2, 3, 3, 3),)))

    controller._on_matrix_frame_action("open_in_contour", context)

    assert selected == [context]


def test_selected_frames_are_staged_for_contour(qapp, tmp_path, monkeypatch) -> None:
    controller = object.__new__(DesktopController)
    controller._project_id = "project-1"
    controller._workspace = SimpleNamespace(
        image_representation_combo=SimpleNamespace(currentData=lambda: "image-1"),
        vector_representation_combo=SimpleNamespace(currentData=lambda: "vector-1"),
    )
    controller._action_availability = lambda _action: (True, "")
    controller._frames_per_row_arguments = lambda: ("--frames-per-row", "70")
    controller._error = pytest.fail
    messages = []
    controller.shell = SimpleNamespace(
        statusBar=lambda: SimpleNamespace(showMessage=lambda *args: messages.append(args)),
    )
    exports = []
    controller.service = SimpleNamespace(
        export_artifact_version=lambda _project, version, destination: (
            exports.append((version.filename, destination)),
            destination.write_bytes(b"file"),
        ),
    )
    controller._active_frame_files = lambda x, y: (
        ("image", SimpleNamespace(representation_id="image-1"), SimpleNamespace(filename=f"{x}_{y}.png")),
        ("vector", SimpleNamespace(representation_id="vector-1"), SimpleNamespace(filename=f"{x}_{y}.cif")),
    )
    launches = []
    controller._launch_managed_plugin = lambda plugin, *, arguments: (
        launches.append((plugin, arguments)) or SimpleNamespace(wait=lambda: None)
    )
    monkeypatch.setattr(
        "kraken_hub.presentation.qt.parts.show_matrix_context_menu.mkdtemp",
        lambda **_kwargs: str(tmp_path / "stage"),
    )
    (tmp_path / "stage").mkdir()
    context = SimpleNamespace(selection=FrameSelection((FrameRect(2, 3, 3, 3),)))

    controller._open_selected_frames_in_contour(context)

    assert [item[0] for item in exports] == ["2_3.png", "2_3.cif", "3_3.png", "3_3.cif"]
    assert launches == [
        (
            "contour",
            (
                "--input-dir",
                str(tmp_path / "stage" / "images"),
                "--frames-per-row",
                "70",
                "--cif-dir",
                str(tmp_path / "stage" / "vectors"),
            ),
        )
    ]
    assert len(messages) == 1

    errors = []
    controller._error = errors.append
    controller._active_frame_files = lambda _x, _y: ()
    empty_stage = tmp_path / "empty-stage"
    empty_stage.mkdir()
    monkeypatch.setattr(
        "kraken_hub.presentation.qt.parts.show_matrix_context_menu.mkdtemp",
        lambda **_kwargs: str(empty_stage),
    )

    controller._open_selected_frames_in_contour(context)

    assert errors == ["У выбранных кадров нет доступных изображений."]
    assert len(launches) == 1
    assert not empty_stage.exists()
