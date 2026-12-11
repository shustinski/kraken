from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtCore import QTimer

from kraken_core.frame_matrix.qt import FrameContext, FrameMatrixWidget, FrameRect, FrameSelection
from kraken_hub.presentation.qt.layer_matrix import LayerFrameMatrixWidget
from kraken_hub.presentation.qt.parts.show_matrix_context_menu import ShowMatrixContextMenuMixin


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _Host:
    def __init__(self, *, assign: bool = False, vector_file: object | None = None) -> None:
        self.assign = assign
        self.vector_file = vector_file

    def can_assign_work(self) -> bool:
        return self.assign

    def can_open_in_contour(self) -> bool:
        return True

    def vector_file_for(self, x: int, y: int) -> object | None:
        return self.vector_file


def _visible(view: LayerFrameMatrixWidget, selection: FrameSelection) -> list[tuple[str, str]]:
    context = FrameContext(1, 1, view.cell_data(1, 1), selection)
    return [(action.id, title) for action, title in view.visible_frame_actions(context)]


def test_layer_matrix_shares_the_kraken_matrix_class(qapp):
    assert issubclass(LayerFrameMatrixWidget, FrameMatrixWidget)


def test_single_frame_actions(qapp):
    view = LayerFrameMatrixWidget(4, 4)
    view.set_action_host(_Host())

    assert _visible(view, FrameSelection.single(1, 1)) == [
        ("export_files", "Выгрузить файлы кадра…"),
        ("open_in_contour", "Открыть в Contour"),
        ("topology", "Геометрия · выбранные кадры"),
        ("compare_cif", "Сравнить версии CIF кадра…"),
        ("frame_properties", "Свойства кадра…"),
    ]


def test_multi_frame_selection_hides_frame_properties(qapp):
    view = LayerFrameMatrixWidget(4, 4)
    view.set_action_host(_Host(assign=True, vector_file=object()))

    assert _visible(view, FrameSelection((FrameRect(1, 1, 3, 1),))) == [
        ("export_files", "Выгрузить файлы выбранных кадров (3)…"),
        ("open_in_contour", "Открыть в Contour"),
        ("topology", "Геометрия · выбранные кадры"),
        ("create_work", "Создать работу по кадрам…"),
    ]


def test_assign_work_and_vector_properties_follow_host(qapp):
    view = LayerFrameMatrixWidget(4, 4)
    view.set_action_host(_Host(assign=True, vector_file=object()))

    assert [action_id for action_id, _title in _visible(view, FrameSelection.single(1, 1))] == [
        "export_files",
        "open_in_contour",
        "topology",
        "compare_cif",
        "create_work",
        "vector_properties",
        "frame_properties",
    ]


@pytest.mark.parametrize("choice", ["Добавить в план…", "Выдать сейчас…", "Отмена"])
def test_create_work_action_uses_context_selection_and_checks_permission(qapp, choice):
    scopes = []
    issues = []
    errors = []
    host = ShowMatrixContextMenuMixin()
    host._project_id = "project"
    host.shell = None
    host._workspace = SimpleNamespace(
        _selected_layer_id="layer", image_representation_combo=SimpleNamespace(currentData=lambda: "images"),
    )
    host._has_permission = lambda _: False
    host._error = errors.append
    host.open_work_planning = lambda *, matrix_scope: scopes.append(matrix_scope)
    host.issue_work_dialog = lambda **kwargs: issues.append(kwargs)
    view = LayerFrameMatrixWidget(4, 4)
    selection = FrameSelection((FrameRect(1, 1, 2, 1), FrameRect(4, 4, 4, 4)))
    context = FrameContext(1, 1, view.cell_data(1, 1), selection)
    host._on_matrix_frame_action("create_work", context)
    assert errors and not scopes
    host._has_permission = lambda _: True

    prompts = []

    def choose():
        dialog = qapp.activeModalWidget()
        assert isinstance(dialog, QMessageBox)
        prompts.append(dialog.text())
        next(button for button in dialog.buttons() if button.text() == choice).click()

    QTimer.singleShot(0, choose)
    host._on_matrix_frame_action("create_work", context)
    assert prompts == ["Выбрано кадров: 3"]
    coordinates = ((1, 1), (2, 1), (4, 4))
    assert scopes == ([("layer", coordinates)] if choice == "Добавить в план…" else [])
    assert issues == (
        [{"layer_id": "layer", "image_representation_id": "images", "coordinates": coordinates}]
        if choice == "Выдать сейчас…" else []
    )


@pytest.mark.parametrize("selection", [FrameSelection(), FrameSelection((FrameRect(1, 1, 101, 100),))])
def test_create_work_rejects_invalid_selection_before_choosing_destination(selection):
    host = ShowMatrixContextMenuMixin()
    host._workspace = SimpleNamespace(_selected_layer_id="layer")
    host.can_assign_work = lambda: True
    errors = []
    host._error = errors.append
    host._on_matrix_frame_action("create_work", SimpleNamespace(selection=selection))
    assert len(errors) == 1
