"""Shared decode / LRU / conflict-from-image keep fingerprints stable."""

from __future__ import annotations

from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np

from karakal.core.grid_anomaly import (
    analyze_grid_frame_path,
    clear_grid_decode_cache,
    _load_cv2_grayscale_image,
)
from karakal.core.pair_conflict import (
    analyze_class_conflict_frame_paths,
    analyze_class_conflict_images,
)
from karakal.core.synthetic_chip import LayerStyle
from karakal.core.synthetic_validation import make_case


def _write_pair(folder: Path, index: int, ones, zeros) -> tuple[Path, Path]:
    ones_dir = folder / "ones"
    zeros_dir = folder / "zeros"
    ones_dir.mkdir(parents=True, exist_ok=True)
    zeros_dir.mkdir(parents=True, exist_ok=True)
    ones_path = ones_dir / f"TEST_{index:05d}.jpg"
    zeros_path = zeros_dir / f"TEST_inv_{index:05d}.jpg"
    cv2.imencode(".jpg", (ones.astype(np.uint8) * 255))[1].tofile(str(ones_path))
    cv2.imencode(".jpg", (zeros.astype(np.uint8) * 255))[1].tofile(str(zeros_path))
    return ones_path, zeros_path


def test_analyze_grid_frame_path_accepts_preloaded_image(tmp_path: Path) -> None:
    frame = make_case("open", 0, LayerStyle())
    ones_path, _zeros = _write_pair(tmp_path, 0, frame.masks["a"] > 0, frame.masks["b"] > 0)
    clear_grid_decode_cache()
    loaded = _load_cv2_grayscale_image(ones_path)
    assert loaded is not None
    via_path = analyze_grid_frame_path(ones_path, frame_id="0", use_cache=False)
    via_image = analyze_grid_frame_path(ones_path, frame_id="0", use_cache=False, image=loaded)
    assert via_path is not None and via_image is not None
    assert via_path.broken_cells == via_image.broken_cells
    assert repr(via_path) == repr(via_image)


def test_class_conflict_images_matches_path_api(tmp_path: Path) -> None:
    frame = make_case("bridge", 1, LayerStyle())
    ones_path, zeros_path = _write_pair(tmp_path, 1, frame.masks["a"] > 0, frame.masks["b"] > 0)
    clear_grid_decode_cache()
    image_a = _load_cv2_grayscale_image(ones_path)
    image_b = _load_cv2_grayscale_image(zeros_path)
    assert image_a is not None and image_b is not None
    from_paths = analyze_class_conflict_frame_paths(ones_path, zeros_path, frame_id="1", use_cache=False)
    from_images = analyze_class_conflict_images(
        image_a,
        image_b,
        frame_id="1",
        ones_path=ones_path,
        zeros_path=zeros_path,
        use_cache=False,
    )
    assert from_paths is not None and from_images is not None
    assert repr(from_paths) == repr(from_images)


def test_decode_lru_returns_same_array_identity_on_hit(tmp_path: Path) -> None:
    frame = make_case("clean", 2, LayerStyle())
    ones_path, _zeros = _write_pair(tmp_path, 2, frame.masks["a"] > 0, frame.masks["b"] > 0)
    clear_grid_decode_cache()
    first = _load_cv2_grayscale_image(ones_path)
    second = _load_cv2_grayscale_image(ones_path)
    assert first is not None and second is first
