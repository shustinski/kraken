from __future__ import annotations

from threading import Event

import cv2
import numpy as np
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from cartograph.domain.coordinates import GridCoordinate
from cartograph.domain.topology import four_neighborhood_edges, select_window, unit_square_cycles
from cartograph.presentation.qt.window import CartographWindow

from .helpers import grid_from_tiles, tile_at


def test_register_numbered_folder_with_row_width(qtbot, tmp_path, monkeypatch):
    scene = np.random.default_rng(42).integers(0, 256, (256, 256), dtype=np.uint8)
    for index in range(9):
        row, col = divmod(index, 3)
        image = scene[row * 80 : row * 80 + 96, col * 80 : col * 80 + 96]
        assert cv2.imwrite(str(tmp_path / f"{index:04d}.png"), image)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, message: errors.append(message))
    window = CartographWindow()
    qtbot.addWidget(window)
    window._path.setText(str(tmp_path))
    window._frames_per_row.setValue(3)
    window._overlap_x.setValue(16)
    window._overlap_y.setValue(16)
    project = tmp_path / "layer.cartograph.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(project), ""))
    assert not window._stitch_action.isEnabled()
    window._create_button.click()
    qtbot.waitUntil(lambda: window._worker is None)
    assert not errors and project.is_file()
    assert window._results is None
    assert window.tabs.currentWidget() is window._matrix
    assert window._project.center == GridCoordinate(1, 1)
    assert window._stitch_action.isEnabled()
    assert (window._matrix.matrix_width, window._matrix.matrix_height) == (3, 3)
    window.show()
    matrix = window._matrix
    matrix.set_zoom_factor(1.5)
    window._detach_action.trigger()
    assert matrix.window() is window._matrix_window and window._matrix_window.isVisible()
    assert window.tabs.indexOf(matrix) == -1
    window._matrix_window.close()
    assert window.tabs.currentWidget() is matrix and matrix.zoom_factor() == 1.5
    window._detach_action.trigger()
    assert not list(tmp_path.rglob("quartets-*"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(project), ""))
    window._open_action.trigger()
    qtbot.waitUntil(lambda: window._worker is None)
    assert len(window._grid.tiles) == 9 and window._grid.overlap_x_px == 16
    assert window._matrix_window is None and window.tabs.currentWidget() is window._matrix
    assert window._results is None


def test_busy_window_closes_after_project_loader_stops(qtbot, tmp_path, monkeypatch):
    window = CartographWindow()
    qtbot.addWidget(window)
    window.show()
    release = Event()

    def load(request):
        assert release.wait(5)
        raise OSError("load interrupted")

    monkeypatch.setattr("cartograph.presentation.qt.window.load_registration_grid", load)
    window._load_project(tmp_path, None)
    try:
        assert not window._create_button.isEnabled()
        assert window._progress.isVisible()
        assert not window.close()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.isVisible())
    assert window._worker is None


def test_project_error_allows_retry(qtbot, tmp_path, monkeypatch):
    window = CartographWindow()
    qtbot.addWidget(window)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, message: errors.append(message))
    for attempt in (1, 2):
        window._load_project(tmp_path / "missing", None)
        qtbot.waitUntil(lambda: window._worker is None)
        assert len(errors) == attempt and "missing" in errors[-1]
        assert window._create_button.isEnabled() and not window._stitch_action.isEnabled()


def test_full_window_has_twelve_primary_edges() -> None:
    tiles = [tile_at(r, c, 32, 32) for r in range(3) for c in range(3)]
    grid = grid_from_tiles(tiles)
    window = select_window(grid, GridCoordinate(1, 1))
    assert len(window.tiles) == 9
    edges = four_neighborhood_edges(set(window.tiles))
    assert len(edges) == 12
    assert len(unit_square_cycles(set(window.tiles))) == 4


def test_window_slides_and_clips_at_origin() -> None:
    tiles = [tile_at(r, c, 32, 32) for r in range(4) for c in range(4)]
    grid = grid_from_tiles(tiles)
    corner = select_window(grid, GridCoordinate(0, 0))
    assert sorted(corner.tiles) == [
        GridCoordinate(0, 0),
        GridCoordinate(0, 1),
        GridCoordinate(1, 0),
        GridCoordinate(1, 1),
    ]
    interior = select_window(grid, GridCoordinate(2, 2))
    assert GridCoordinate(1, 1) in interior.tiles
    assert GridCoordinate(3, 3) in interior.tiles
