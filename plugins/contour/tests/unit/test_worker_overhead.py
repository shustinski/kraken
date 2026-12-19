"""Regression contracts for Contour batch and geometry buffer paths."""

from __future__ import annotations

from itertools import pairwise

import cv2
import numpy as np
import pytest
import shapely

from contour._native import backend
from contour.application.processing import ContourExtractionSettings, DisplaySettings, SaveOptions
from contour.application.use_cases.processing import process_image_path_timed
from contour.batch_worker import BatchChunkRequest, process_batch_chunk
from contour.domain import PolygonData

pytestmark = pytest.mark.fast


def test_worker_avoids_editor_copies_and_disabled_hull_filter(tmp_path, monkeypatch):
    image = np.zeros((64, 64), np.uint8)
    image[6:25, 7:29] = 255
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), image)
    settings = ContourExtractionSettings(min_area=0, min_solidity=0)
    normal, _ = process_image_path_timed(str(path), {"steps": []}, settings)
    assert len(normal.polygons) == len(normal.recognition_base_polygons) == 1
    normal.polygons[0].points.clear()
    assert normal.recognition_base_polygons[0].points
    calls = []
    for cls, name in [(PolygonData, "clone"), (cv2, "convexHull"), (backend, "integer_points")]:
        original = getattr(cls, name)

        def track(*args, func=original, key=name, **kwargs):
            calls.append(key)
            return func(*args, **kwargs)

        monkeypatch.setattr(cls, name, track)
    row = process_batch_chunk(
        BatchChunkRequest(
            0,
            (str(path),),
            {"steps": []},
            settings.to_dict(),
            str(tmp_path),
            SaveOptions().to_dict(),
            DisplaySettings().to_dict(),
        )
    ).metadata[0]
    assert row.error is None and row.polygon_count == 1
    assert (tmp_path / "sample.cif").is_file()
    assert calls == []


@pytest.mark.parametrize("offset", [0.0, 2.0, -1.0])
def test_batch_cif_keeps_holes_offset_and_order(tmp_path, offset):
    image = np.zeros((100, 100), np.uint8)
    image[6:95, 7:90] = 255
    image[25:50, 30:60] = 0
    path = tmp_path / "hole.png"
    assert cv2.imwrite(str(path), image)
    settings = ContourExtractionSettings(
        retrieval_mode="RETR_TREE", min_solidity=0.5, metal_conductor_size_offset_px=offset
    )
    normal, _ = process_image_path_timed(str(path), {"steps": []}, settings, str(tmp_path))
    assert len(normal.polygons) == 2 and normal.polygons[1].parent_id == 1
    original = (tmp_path / "hole.cif").read_bytes()
    folder = tmp_path / "worker"
    folder.mkdir()
    row = process_batch_chunk(
        BatchChunkRequest(
            0,
            (str(path),),
            {"steps": []},
            settings.to_dict(),
            str(folder),
            SaveOptions().to_dict(),
            DisplaySettings().to_dict(),
        )
    ).metadata[0]
    assert row.error is None and row.polygon_count == 2
    assert (folder / "hole.cif").read_bytes() == original


def test_canonical_binary_mask_skips_histogram_but_owns_output(monkeypatch):
    img = np.zeros((31, 47), np.uint8)
    img[:, ::2] = 255

    def unexpected(*_):
        pytest.fail("a normalized mask must not collect another histogram")

    monkeypatch.setattr(cv2, "calcHist", unexpected)
    result = backend.binary_mask(img)
    np.testing.assert_array_equal(result, img)
    assert not np.shares_memory(result, img)


@pytest.mark.parametrize("values", [(1, 127), (0, 254), (0, 1, 255), (0, 23, 220, 255)])
def test_noncanonical_masks_preserve_threshold_selection(values):
    image = np.resize(np.array(values, np.uint8), (113, 117))
    for source in (image, image[:, ::-1]):
        expected = (
            cv2.compare(source, 0, cv2.CMP_GT)
            if len(values) <= 2
            else cv2.threshold(source, 0, 255, cv2.THRESH_OTSU)[1]
        )
        np.testing.assert_array_equal(backend.binary_mask(source), expected)


def test_geos_receives_packed_coordinates(monkeypatch):
    create = shapely.polygons
    observed = []

    def capture(points):
        observed.append(points)
        return create(points)

    monkeypatch.setattr(shapely, "polygons", capture)
    ring = [(float(x), float(x * x)) for x in range(20)]
    assert backend.ring_valid_geos(ring)
    assert not backend.ring_valid_geos([*ring, ring[4]])
    assert all(isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous for a in observed)
    np.testing.assert_array_equal(observed[0], ring)


def test_duplicate_invalid_repair_candidates_checked_once(monkeypatch):
    mask = np.zeros((70, 70), np.uint8)
    # Two touching squares have the same retracing vertex in both chain modes.
    mask[5:25, 5:25] = 255
    mask[25:45, 25:45] = 255
    mask[5:24:3, 4] = 255
    create = shapely.polygons
    calls = []

    def capture(points):
        calls.append(np.asarray(points).tobytes())
        return create(points)

    monkeypatch.setattr(shapely, "polygons", capture)
    assert backend.vector_repair_candidates(mask) is not None
    assert calls
    assert all(a != b for a, b in pairwise(calls))


def test_component_mapping_uses_original_labels_without_numpy_index_arrays(monkeypatch):
    mask = np.zeros((45, 61), np.uint8)
    mask[::2, ::2] = 255
    mask[1:6, 1:6] = 255
    seeds = np.zeros_like(mask)
    seeds[1, 1:4] = 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    assert count > 256
    selected = stats[:, cv2.CC_STAT_AREA] >= 5
    selected[0] = False
    expected = selected[labels].astype(np.uint8) * 255

    def unexpected(*_):
        pytest.fail("label lookup must not convert the table to a Python byte array")

    monkeypatch.setattr(np, "frombuffer", unexpected)
    np.testing.assert_array_equal(backend.component_area(mask, 5, 0), expected)
    np.testing.assert_array_equal(backend.seeded_components(mask, seeds, 3), expected)


def test_extraction_reads_invariant_settings_once_per_frame():
    defaults = ContourExtractionSettings(epsilon=0, min_perimeter=0)
    reads = []

    class Settings:
        def __getattr__(self, name):
            reads.append(name)
            return getattr(defaults, name)

    mask = np.zeros((130, 130), np.uint8)
    for y in range(1, 120, 12):
        for x in range(1, 120, 12):
            mask[y : y + 5, x : x + 5] = 255
    assert len(backend.vector_extract(mask, Settings())) == 100
    for name in (
        "min_area",
        "min_perimeter",
        "max_perimeter",
        "min_points",
        "min_bbox_width",
        "min_aspect_ratio",
        "epsilon",
        "min_polygon_angle",
    ):
        assert reads.count(name) == 1, name
