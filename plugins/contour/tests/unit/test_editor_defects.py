from __future__ import annotations

import numpy as np
import pytest
from kraken_core.theme import theme_palette
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QMessageBox

from contour.application.processing import DisplaySettings
from contour.domain import PolygonData
from contour.graphics.editor_scene import PolygonEditorScene
from contour.widget import PolygonExtractionWidget


def polygons():
    return [
        PolygonData(id=1, points=[(10, 10), (30, 10), (30, 30), (10, 30)]),
        PolygonData(id=2, points=[(45, 10), (65, 10), (65, 30), (45, 30)]),
        PolygonData(id=3, points=[(80, 80), (90, 80), (90, 90), (80, 90)], category="via", shape_hint="box"),
    ]


def test_dark_palette_matches_widgets(qapp):
    dark = theme_palette("dark")
    assert dark.color(QPalette.ColorRole.Base).lightness() < 80
    assert dark.color(QPalette.ColorRole.PlaceholderText).lightness() > 100
    assert theme_palette("light").color(QPalette.ColorRole.Base).lightness() > 200


def test_via_has_separate_persisted_color(qapp):
    settings = DisplaySettings.from_dict({})
    assert settings.via_color == "#FACC15"
    settings.via_color = "#AA44FF"
    assert DisplaySettings.from_dict(settings.to_dict()).via_color == "#AA44FF"
    scene = PolygonEditorScene()
    scene.set_display_settings(settings)
    scene.set_polygons(polygons(), scan_repair=False)
    assert scene._polygon_items[3].pen().color() == QColor("#AA44FF")
    assert scene._polygon_items[1].pen().color() == QColor(settings.external_color)


@pytest.mark.parametrize("remove_vias", [True, False, None])
@pytest.mark.parametrize("minority_vias", [True, False])
def test_mixed_frame_review_is_nonmodal_and_undoable(qtbot, remove_vias, minority_vias):
    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    mixed = polygons()
    if not minority_vias:
        for polygon in mixed:
            polygon.category = "conductor" if polygon.category == "via" else "via"
            polygon.shape_hint = "box" if polygon.category == "via" else "polygon"
    widget._workspace.apply_loaded_frame(
        "mixed.png", source_image=np.zeros((120, 120, 3), dtype=np.uint8), polygons=mixed
    )
    widget._sync_current_state_views()
    widget.show()
    qtbot.waitUntil(widget._editor_polygons_are_current_frame, timeout=5000)
    widget._review_mixed_frame()
    prompt = widget._mixed_frame_prompt
    assert prompt is not None and prompt.isVisible()
    assert not prompt.isModal()
    minority_choice = QMessageBox.StandardButton.Yes if minority_vias else QMessageBox.StandardButton.No
    assert prompt.defaultButton() is prompt.button(minority_choice)
    assert "2" in prompt.text() and "1" in prompt.text()
    assert widget.polygon_editor._editor_scene._polygon_items[3].pen().color() == QColor("#EF4444")
    if remove_vias is None:
        prompt.button(QMessageBox.StandardButton.Cancel).click()
        assert len(widget.get_polygons()) == 3
        assert not widget.polygon_editor._editor_scene._review_highlight_ids
    else:
        prompt.button(QMessageBox.StandardButton.Yes if remove_vias else QMessageBox.StandardButton.No).click()
        expected = (2 if remove_vias else 1) if minority_vias else (1 if remove_vias else 2)
        assert len(widget.get_polygons()) == expected
        widget.polygon_editor._editor_scene.undo_stack.undo()
        assert len(widget.get_polygons()) == 3
    widget._workspace._current_state.polygons_dirty = False
    widget._workspace.sync_polygon_reference_to_current(widget._workspace.current_image_path)
    widget.close()


@pytest.mark.parametrize("navigation", ["arrow", "neighbor"])
def test_navigation_displays_finished_recognition(qtbot, monkeypatch, tmp_path, navigation):
    from PyQt6.QtCore import QSignalBlocker

    from contour.application.processing import BatchImageResult

    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    import cv2

    paths = [str(tmp_path / "nav_a.png"), str(tmp_path / "nav_b.png")]
    for path in paths:
        cv2.imwrite(path, np.zeros((120, 120, 3), dtype=np.uint8))
    widget._workspace._image_paths = paths
    widget._set_image_list_paths(paths)
    for path in paths:
        widget._workspace.apply_loaded_frame(
            path, source_image=np.zeros((120, 120, 3), dtype=np.uint8), polygons=[], make_current=False
        )
    with QSignalBlocker(widget.recognition_mode_combo):
        widget.recognition_mode_combo.setCurrentIndex(widget.recognition_mode_combo.findData("conductors"))
    results = []

    def recognize(*, debounced=False):
        path = widget._workspace.current_image_path
        state = widget._workspace.current_state
        if state is None:
            return
        result = BatchImageResult(
            image_path=path,
            source_image=state.source_image,
            preprocessed_image=state.preprocessed_image,
            mask_image=np.ones((120, 120), dtype=np.uint8),
            pipeline_config=widget.get_pipeline(),
            polygons=[polygons()[0]],
        )
        widget._preview_running_request_id = 77
        widget._on_preview_processing_result(77, result)
        widget._on_preview_processing_finished(77)
        results.append(path)

    monkeypatch.setattr(widget, "process_current_image", recognize)
    widget.show()
    for index, path in enumerate(paths):
        if navigation == "arrow":
            widget._on_frame_navigation_requested(index)
        else:
            widget._on_neighbor_frame_activated(path)
        qtbot.waitUntil(lambda path=path: path in results, timeout=8000)
        qtbot.waitUntil(lambda: widget._editor_polygons_are_current_frame(), timeout=5000)
        assert len(widget.get_polygons()) == 1
        assert widget.polygon_editor._editor_scene._polygon_items[1].isVisible()
    widget._workspace.sync_polygon_reference_to_current(widget._workspace.current_image_path)
    widget.close()


def test_neighbor_vectors_show_recognition_before_a_cif_is_saved(qtbot):
    from PyQt6.QtCore import QSignalBlocker

    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    with QSignalBlocker(widget.show_neighbor_frames_checkbox):
        widget.show_neighbor_frames_checkbox.setChecked(True)
    widget.show_neighbor_vectors_checkbox.setChecked(True)
    widget._workspace.apply_loaded_frame(
        "recognized.png", source_image=np.zeros((120, 120, 3), dtype=np.uint8), polygons=polygons()
    )
    widget._workspace.current_state.recognition_produced = True
    vectors, size = widget._neighbor_frame_vectors("recognized.png")
    assert [p.id for p in vectors] == [1, 2, 3]
    assert size == (120, 120)
    widget._workspace.sync_polygon_reference_to_current("recognized.png")
    widget.close()


def test_async_frame_display_uses_latest_recognition(qtbot, monkeypatch):
    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    widget._workspace.apply_loaded_frame(
        "pending.png", source_image=np.zeros((120, 120, 3), dtype=np.uint8), polygons=polygons()[:1]
    )
    widget._workspace.current_state.recognition_produced = True
    # The image conversion started before recognition finished, with no vectors.
    widget._pending_editor_frame_apply = ("pending.png", [], True)
    monkeypatch.setattr(widget, "_schedule_deferred_geometry_validation", lambda path: None)
    monkeypatch.setattr(widget, "_schedule_neighbor_frames_after_main_image_ready", lambda: None)
    widget._flush_pending_editor_frame_apply("pending.png")
    assert [p.id for p in widget.get_polygons()] == [1]
    widget._workspace.sync_polygon_reference_to_current("pending.png")
    widget.close()


def test_mixed_frame_focuses_minority_after_frame_centering(qtbot, monkeypatch):
    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    monkeypatch.setattr(widget, "_schedule_invalid_polygon_description_offer", lambda path: None)
    objects = polygons()
    objects[2].points = [(320, 220), (330, 220), (330, 230), (320, 230)]
    objects[2].bbox = (320, 220, 11, 11)
    widget._workspace.apply_loaded_frame(
        "focus.png", source_image=np.zeros((300, 400, 3), dtype=np.uint8), polygons=objects
    )
    widget.resize(1200, 800)
    widget.show()
    widget._sync_current_state_views()
    qtbot.waitUntil(lambda: getattr(widget, "_mixed_frame_prompt", None) is not None)
    qtbot.wait(50)
    center = widget.polygon_editor.mapToScene(widget.polygon_editor.viewport().rect().center())
    assert abs(center.x() - 325) < 5 and abs(center.y() - 225) < 5
    widget._mixed_frame_prompt.reject()
    widget._workspace.sync_polygon_reference_to_current("focus.png")
    widget.close()


def test_adding_a_via_in_the_editor_opens_the_mixed_frame_review(qtbot):
    widget = PolygonExtractionWidget()
    qtbot.addWidget(widget)
    objects = polygons()
    widget._workspace.apply_loaded_frame(
        "editing.png",
        source_image=np.zeros((120, 120, 3), dtype=np.uint8),
        polygons=objects[:2],
    )
    widget._sync_current_state_views()
    widget.show()
    qtbot.waitUntil(widget._editor_polygons_are_current_frame)
    qtbot.wait(20)
    widget.polygon_editor.set_polygons(objects, emit_signal=True)
    try:
        qtbot.waitUntil(lambda: getattr(widget, "_mixed_frame_prompt", None) is not None, timeout=1000)
        assert widget.polygon_editor._editor_scene._review_highlight_ids == {3}
    finally:
        widget._workspace.sync_polygon_reference_to_current("editing.png")
        widget.close()
