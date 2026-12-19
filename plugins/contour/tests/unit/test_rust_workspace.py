"""Saved-state matching and resource limits at the native boundary."""

import numpy as np
import pytest

from contour._native import backend
from contour.domain import PolygonData

pytestmark = pytest.mark.fast


def test_workspace_signatures_ignore_order_but_preserve_parent_and_multiplicity():
    a = PolygonData(1, [(0, 0), (5, 5), (0, 5)])
    b = PolygonData(2, [(2, 2), (3, 3), (2, 3)], True, 1)
    other = b.clone()
    other.id = 37
    other.points[0] = (2.0000004, 2)
    assert backend.workspace_equal([a, b], [other, a])
    assert not backend.workspace_equal([a, b, b], [a, a, b])
    other.points[0] = (2.0000006, 2)
    assert not backend.workspace_equal([a, b], [a, other])
    other.points = b.points
    other.parent_id = None
    assert not backend.workspace_equal([a, b], [a, other])
    assert not backend.editor_same_holes([a, b], [a, other])
    assert not backend.editor_same_holes([a, a], [a, b])
    assert backend.editor_same_holes([a, b], [b, a])


def test_native_worker_admission_and_binary_observation():
    assert backend.worker_limit(6, 20, 6, 2) == 3
    assert backend.worker_limit(6, 0, 0, 5) == 1
    assert backend.worker_limit(0, None, 0, 5) == 1
    assert backend.observation_mask(np.array([[255, 0]], np.uint8)).tolist() == [[True, False]]
    with pytest.raises(ValueError):
        backend.observation_mask(np.array([[100]], np.uint8))


def test_cif_compatibility_helpers_and_illumination_kernel():
    assert backend.cif_distance_squared((2, 0), (-2, 1)) == 17
    assert backend.cif_retraces([(2, 0), (2, 1), (3, 3), (2, 1)])
    assert backend.sem_kernel((200, 1024), 0.1) == 21
