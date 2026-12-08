from __future__ import annotations

import csv
import json

import cv2
import numpy as np
import pytest
from kraken_core.frame_matrix.qt import FrameMatrixWidget, FrameSelection
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog

from cartograph.application.pipeline import VerticalSliceRequest
from cartograph.application.quartets import register_quartets
from cartograph.domain.coordinates import GridCoordinate
from cartograph.domain.registration import RegistrationStatus
from cartograph.infrastructure.opencv import PythonRegistrationBackend
from cartograph.presentation.qt.window import CartographWindow


def test_seam_editor_draws_both_frames_with_local_blending(qtbot, tmp_path):
    from PyQt6.QtCore import QRectF
    from PyQt6.QtGui import QImage, QPainter

    from cartograph.domain.coordinates import Translation2D
    from cartograph.presentation.qt.seam_editor import SeamEditor

    editor = SeamEditor(None)
    qtbot.addWidget(editor)
    paths, poses = {}, {}
    for row in range(2):
        for col in range(2):
            c = GridCoordinate(row, col)
            paths[c] = tmp_path / f"{row}_{col}.png"
            poses[c] = Translation2D(col * 5, row * 5)
            assert cv2.imwrite(str(paths[c]), np.full((8, 8), 40 + 80 * row, np.uint8))
    editor.prepare(paths, poses)
    assert editor.scene.sceneRect() == QRectF(0, 0, 8, 13)
    canvas = QImage(8, 13, QImage.Format.Format_RGB32)
    painter = QPainter(canvas)
    editor.scene.render(painter)
    painter.end()
    assert [canvas.pixelColor(3, y).getRgb()[:3] for y in (1, 6, 11)] == [(40, 40, 40), (40, 0, 120), (120, 120, 120)]
    poses[editor.corner] = Translation2D(-12, -10)
    editor.update_positions()
    assert editor.pixmap.pixmap().isNull()
    assert editor.scene.sceneRect().contains(editor.moving_frame.sceneBoundingRect())
    assert not editor.fixed_frame.pixmap().isNull() and not editor.moving_frame.pixmap().isNull()


def test_batch_button_registers_shared_seam_once_and_reopens_saved_blocks(qtbot, tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    folder_prompts = []
    scene = np.random.default_rng(13).integers(0, 256, (160, 224), dtype=np.uint8)
    for index in range(6):
        row, col = divmod(index, 3)
        y, x = 64 * row, 64 * col
        assert cv2.imwrite(str(frames / f"{index}.png"), scene[y : y + 96, x : x + 96])
    calls = []
    original = PythonRegistrationBackend.register

    def count(self, fixed, moving, hint):
        calls.append(hint.expected)
        return original(self, fixed, moving, hint)

    monkeypatch.setattr(PythonRegistrationBackend, "register", count)

    def choose_folder(*args):
        folder_prompts.append(args)
        return ""

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose_folder)
    window = CartographWindow()
    qtbot.addWidget(window)
    window.show()
    window._path.setText(str(frames))
    window._frames_per_row.setValue(3)
    window._overlap_x.setValue(32)
    window._overlap_y.setValue(32)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path / "m1.cartograph.json"), ""))
    window._create_button.click()
    qtbot.waitUntil(lambda: window._worker is None)
    assert not calls and window._results is None
    for _ in range(2):
        window._stitch_action.trigger()
        assert not folder_prompts
        qtbot.waitUntil(lambda: window._worker is None, timeout=60000)
        assert len(calls) == 7
        results = window._results
        assert window.tabs.currentWidget() is results
        assert not results.isWindow() and not results.editor.isWindow()
        assert results.editor.isVisible() and len(results.editor.images) == 4
        assert results.model.rowCount() == 2
        output = results.model.blocks[0].mosaic.parent
        assert output.parent == tmp_path
        assert (output / "shifts.csv").is_file()
        for block in results.model.blocks:
            assert block.mosaic.is_file()
            assert block.mosaic.with_suffix(".json").is_file()
            image = cv2.imdecode(np.frombuffer(block.mosaic.read_bytes(), np.uint8), 0)
            assert image.shape[0] >= 159 and image.shape[1] >= 159
            for edge in block.solution.graph.edges:
                a, b = edge.source, edge.target
                assert abs(edge.measurement.dx - (b.col - a.col) * 64) < 1
                assert abs(edge.measurement.dy - (b.row - a.row) * 64) < 1
        results.open_map()
        assert results.map.isWindow() and results.map.isVisible()
        assert isinstance(results.map.matrix, FrameMatrixWidget)
        assert (results.map.matrix.matrix_width, results.map.matrix.matrix_height) == (2, 1)
        assert len(results.map.matrix.cell_visuals()) == 2
    results.map.matrix.set_selection(FrameSelection.single(1, 1))
    editor = results.editor
    assert editor.isVisible() and editor.seams.count() == 2
    pair = (GridCoordinate(0, 1), GridCoordinate(1, 1))
    assert editor.pair == pair
    before = [b.closure() for b in results.model.blocks]
    initial = editor.value
    assert results.model.columnCount() == 2
    assert results.table.horizontalHeader().sortIndicatorSection() == 1
    results.table.sortByColumn(0, Qt.SortOrder.DescendingOrder)
    assert results.proxy.index(0, 0).data() == "(0, 1)"
    results.open_row(results.proxy.index(0, 0))
    assert editor.block.solution.center == GridCoordinate(0, 1)
    results.open_origin(GridCoordinate(0, 0))
    assert results.split.indexOf(results.table) == 1
    editor.activateWindow()
    editor.view.setFocus()
    qtbot.wait(50)
    qtbot.keyClick(editor.view, Qt.Key.Key_Space)
    assert editor.pair != pair
    qtbot.keyClick(editor.view, Qt.Key.Key_Space)
    assert editor.pair == pair
    qtbot.keyClick(editor.view, Qt.Key.Key_Right)
    assert editor.value.dx == pytest.approx(initial.dx + 1)
    assert results.model.index(0, 0).data(Qt.ItemDataRole.BackgroundRole).name() == "#287447"
    assert all(b.edits[pair].dx == pytest.approx(initial.dx + 1) for b in results.model.blocks)
    assert results.model.blocks[0].closure().dx == pytest.approx(before[0].dx + 1)
    assert results.model.blocks[1].closure().dx == pytest.approx(before[1].dx - 1)
    assert results.map.matrix.border_colors()[(2, 1)].name() == "#2682ff"
    qtbot.keyClick(editor.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert editor.value.dx == pytest.approx(initial.dx)
    assert results.model.index(0, 0).data(Qt.ItemDataRole.BackgroundRole) is None
    assert all(not b.edits for b in results.model.blocks)
    qtbot.keyClick(editor.view, Qt.Key.Key_Right)
    from cartograph.application.pipeline import RunLocalVerticalSlice

    preview = RunLocalVerticalSlice().execute(
        VerticalSliceRequest(frames, GridCoordinate(1, 1), frames_per_row=3, overlap_x_px=32, overlap_y_px=32)
    )
    adjusted = next(e for e in preview.solution.graph.edges if (e.source, e.target) == pair)
    assert adjusted.measurement.dx == pytest.approx(initial.dx + 1)
    assert adjusted.result.method.value == "manual"
    assert len(calls) == 7
    csv_path = tmp_path / "results.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(csv_path), ""))
    results.export()
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file, delimiter=";"))
    assert len(rows) == 3
    assert "Невязка" in rows[0][4]
    assert sorted(row[1] for row in rows[1:]) == ["0.png, 1.png, 3.png, 4.png", "1.png, 2.png, 4.png, 5.png"]


def test_sparse_grid_marks_nominal_placement_when_no_seams_match(tmp_path):
    tiles = []
    for row, col in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2)):
        name = f"f{row}_{col}.png"
        assert cv2.imwrite(str(tmp_path / name), np.zeros((40, 40), np.uint8))
        tiles.append({"row": row, "col": col, "path": name})
    manifest = tmp_path / "grid.json"
    manifest.write_text(json.dumps({"tiles": tiles}))
    blocks = []
    register_quartets(
        VerticalSliceRequest(manifest, GridCoordinate(0, 0)),
        tmp_path,
        progress=lambda *args: None,
        on_block=blocks.append,
    )
    (block,) = blocks
    assert block.solution.status == RegistrationStatus.FAILED
    assert len(block.solution.graph.edges) == 4
    assert block.mosaic.is_file()
    assert block.solution.poses == block.nominal
    assert "по раскладке" in block.seam_values(0)[10]
    assert block.seam_values(0)[3] == ""
    assert block.closure() is None


def test_overlap_pixels_respects_intersection_modes_and_subpixel_shift():
    from cartograph.domain.coordinates import Translation2D
    from cartograph.presentation.qt.seam_editor import overlap_pixels

    a = np.array([[160, 200, 100, 64]], np.uint8)
    b = np.array([[100, 32, 128]], np.uint8)
    delta = Translation2D(1, 0)
    np.testing.assert_array_equal(overlap_pixels(a, b, delta, "sum"), [[255, 132, 192]])
    np.testing.assert_array_equal(overlap_pixels(a, b, delta, "multiply"), [[78, 13, 32]])
    np.testing.assert_array_equal(overlap_pixels(a, b, delta, "xor"), [[172, 68, 192]])
    rgb = overlap_pixels(a, b, delta, "rb")
    np.testing.assert_array_equal(rgb[0], [[200, 0, 100], [100, 0, 32], [64, 0, 128]])
    np.testing.assert_array_equal(overlap_pixels(a, b, delta, "alpha"), [[150, 66, 96]])
    np.testing.assert_array_equal(overlap_pixels(a, b, delta, "hard_seam"), b)
    np.testing.assert_array_equal(overlap_pixels(a, b, delta, "difference"), [[100, 68, 64]])
    np.testing.assert_array_equal(overlap_pixels(a, b, delta, "feathered"), [[150, 66, 96]])
    half = overlap_pixels(a, b, Translation2D(0.5, 0), "rb")
    np.testing.assert_array_equal(half[0, :, 2], [66, 80])
    assert overlap_pixels(a, b, Translation2D(-3, 0), "sum") is None
