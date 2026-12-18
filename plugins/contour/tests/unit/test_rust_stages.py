import cv2
import numpy as np

from contour._native import backend


def test_native_adaptive_mask_preserves_cv_threshold():
    assert callable(getattr(backend, "adaptive_segmentation_mask", None))
    gray = np.arange(49, dtype=np.uint8).reshape(7, 7) * 4
    for dark in [False, True]:
        for method, code in [("mean", cv2.ADAPTIVE_THRESH_MEAN_C), ("gaussian", cv2.ADAPTIVE_THRESH_GAUSSIAN_C)]:
            expected = cv2.adaptiveThreshold(
                gray, 255, code, cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY, 3, 2.5
            )
            np.testing.assert_array_equal(backend.adaptive_segmentation_mask(gray, dark, 3, 2.5, method), expected)


def test_native_mask_overlap_and_border_geometry():
    assert callable(getattr(backend, "stage_mask_iou", None))
    assert backend.stage_mask_iou(None, np.zeros((2, 2), np.uint8)) == 0.0
    assert backend.stage_mask_iou(np.ones((2, 2), np.uint8), np.eye(2, dtype=np.uint8)) == 0.5
    assert backend.stage_border_touch([(1, 5), (5, 5)], 10, 10, 1)
    assert not backend.stage_border_touch([(2, 5), (5, 5)], 10, 10, 1)


def test_native_renumber_preserves_parent_and_unknown_parent():
    from types import SimpleNamespace

    polygons = [
        SimpleNamespace(id=10, parent_id=None),
        SimpleNamespace(id=20, parent_id=10),
        SimpleNamespace(id=30, parent_id=99),
    ]
    backend.stage_renumber(polygons)
    assert [(p.id, p.parent_id) for p in polygons] == [(1, None), (2, 1), (3, 99)]
