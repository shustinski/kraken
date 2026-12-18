import numpy as np
import pytest
from shapely import box

from contour._native import backend
from contour.domain import PolygonData


def test_native_stitched_projects_and_preserves_holes():
    assert hasattr(backend, "stitched_project")
    matrix = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 7.0], [0.0, 0.0, 1.0]])
    assert backend.stitched_project(box(0, 0, 2, 3), matrix).bounds == (5.0, 7.0, 7.0, 10.0)
    records = [
        PolygonData(1, [(0, 0), (10, 0), (10, 10), (0, 10)]),
        PolygonData(2, [(2, 2), (4, 2), (4, 4), (2, 4)], is_hole=True, parent_id=1),
    ]
    assert backend.stitched_families(records)[1].area == 96.0
    records[1].parent_id = 99
    with pytest.raises(ValueError, match="Вырез"):
        backend.stitched_families(records)


def test_native_stitched_raster_accumulation_averages_overlap():
    assert hasattr(backend, "stitched_accumulate")
    sums = np.zeros((2, 3, 3), np.float64)
    counts = np.zeros((2, 3), np.int32)
    image = np.full((2, 3, 3), 20, np.uint8)
    matrix = np.eye(3)
    backend.stitched_accumulate(image, matrix, (0, 0), (3, 2), sums, counts)
    backend.stitched_accumulate(image + 20, matrix, (0, 0), (3, 2), sums, counts)
    assert np.array_equal(backend.stitched_raster_result(sums, counts), np.full((2, 3, 3), 30, np.uint8))


def test_native_stitched_window_selects_nearest_registered_neighbor():
    assert hasattr(backend, "stitched_window")
    poses = {
        (1, 1): (None, None, box(0, 0, 20, 12)),
        (2, 1): (None, None, box(20, 0, 40, 12)),
        (3, 1): (None, None, box(50000, 0, 50020, 12)),
    }
    origin, size, window = backend.stitched_window(poses, (1, 1), None, 2048)
    assert origin == (0, 0) and size == (40, 12)
    assert window.bounds == (0.0, 0.0, 40.0, 12.0)


def test_native_stitched_rejects_nonfinite_and_degenerate_registration():
    with pytest.raises(ValueError, match="Вырожденное"):
        backend.stitched_validate_matrix(np.full((3, 3), np.nan))
    with pytest.raises(ValueError, match="Вырожденное"):
        backend.stitched_validate_matrix(np.diag([1.0, 1e-8, 1.0]))
