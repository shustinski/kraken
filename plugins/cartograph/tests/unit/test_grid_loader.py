from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cartograph.infrastructure.grid_loader import load_tile_grid
from cartograph.infrastructure.image_io import load_grayscale

from .helpers import unique_scene


@pytest.mark.parametrize("suffix", [".jpg", ".bmp"])
def test_reads_frames_in_cyrillic_folder(tmp_path: Path, suffix: str) -> None:
    folder = tmp_path / "Нейронка"
    folder.mkdir()
    path = folder / f"0000{suffix}"
    pixels = np.full((13, 17), 42, dtype=np.uint8)
    success, encoded = cv2.imencode(suffix, pixels)
    assert success
    path.write_bytes(encoded.tobytes())
    grid = load_tile_grid(folder, frames_per_row=1)
    assert (grid.typical_width, grid.typical_height) == (17, 13)
    np.testing.assert_array_equal(load_grayscale(path).pixels, pixels)


def test_folder_frames_per_row_uses_numeric_order_and_keeps_partial_row(tmp_path: Path) -> None:
    image = np.zeros((16, 16), dtype=np.uint8)
    for name in ("frame10", "frame1", "frame2"):
        assert cv2.imwrite(str(tmp_path / f"{name}.jpg"), image)
    grid = load_tile_grid(tmp_path, frames_per_row=2)
    assert {(coord.row, coord.col): tile.path.stem for coord, tile in grid.tiles.items()} == {
        (0, 0): "frame1", (0, 1): "frame2", (1, 0): "frame10",
    }


def test_directory_loader_maps_kraken_xy_filenames(tmp_path: Path) -> None:
    image = np.clip(unique_scene(32, 40, seed=3), 0, 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "frame_1_2.png"), image)
    cv2.imwrite(str(tmp_path / "frame_2_2.png"), image)
    grid = load_tile_grid(tmp_path, overlap_x=0.1, overlap_y=0.1)
    assert grid.col_count == 2
    assert grid.row_count == 2
    assert grid.get(grid.tiles[next(iter(grid.tiles))].coord) is not None
    coords = set(grid.tiles)
    # 1_2 → x=1,y=2 → col=0,row=1; 2_2 → col=1,row=1
    from cartograph.domain.coordinates import GridCoordinate

    assert GridCoordinate(1, 0) in coords
    assert GridCoordinate(1, 1) in coords


def test_manifest_loader_reads_optional_stage(tmp_path: Path) -> None:
    image = np.clip(unique_scene(16, 16, seed=5), 0, 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), image)
    manifest = {
        "schema": "cartograph.grid.v1",
        "overlap_x": 0.2,
        "overlap_y": 0.2,
        "tiles": [{"path": "a.png", "row": 0, "col": 0, "stage": {"x": 1.5, "y": 2.5}}],
    }
    path = tmp_path / "grid.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    grid = load_tile_grid(path)
    tile = next(iter(grid.tiles.values()))
    assert tile.stage is not None
    assert tile.stage.x == 1.5
    assert tile.width == 16
