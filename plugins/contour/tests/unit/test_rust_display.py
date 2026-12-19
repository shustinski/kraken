"""Numeric display contracts shared by export, preview and the editor."""

from types import SimpleNamespace

import numpy as np
import pytest

from contour._native import backend
from contour.domain import PolygonData

pytestmark = pytest.mark.fast


def test_overlay_normalization_uses_finite_values_and_preserves_source():
    im = np.array([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]], np.float32)[:, ::-1]
    result = backend.debug_overlay(im)
    assert result.shape == (2, 3, 3)
    assert result[0, :, 0].tolist() == [255, 127, 0]
    assert im[0, 1] == 0.5
    assert backend.debug_overlay(np.full((3, 3), np.nan)) is None
    assert backend.debug_overlay(np.empty((0, 2), np.uint8)) is None


def test_overlay_clips_holes_in_record_order_and_ignores_gradient_strokes():
    outer = PolygonData(1, [(-1, 0), (6, 0), (6, 6), (-1, 6)])
    hole = PolygonData(2, [(2, 2), (3, 2), (3, 3), (2, 3)], is_hole=True, parent_id=1)
    stroke = PolygonData(3, [(1, 0), (6, 0), (6, 6)], category="metal_wide_gradient")
    mask = backend.metal_clip((7, 7), [outer, hole, stroke])
    assert mask.sum() == 45 and not mask[2, 2]
    assert backend.metal_clip((7, 7), [stroke]) is None
    # General polygon-to-mask conversion fills every polygon, including holes.
    assert backend.polygon_fill((7, 7), [outer, hole]).min() == 255


def test_properties_and_nearest_debug_candidate_keep_stable_ties():
    poly = PolygonData(1, [(0, 0), (8, 0), (8, 4), (0, 4)])
    area, perimeter, bbox, center, dimensions, angle, aspect, circularity, solidity, extent = (
        backend.conductor_properties(poly.points)
    )
    assert (area, perimeter, bbox, center, dimensions) == (32, 24, (0, 0, 9, 5), (4, 2), (8, 4))
    assert (angle, aspect, solidity) == (0, 2, 1)
    assert circularity == pytest.approx(4 * np.pi * 32 / 576)
    assert extent == pytest.approx(32 / 45)
    a = SimpleNamespace(bbox=(0, 0, 8, 4), accepted=False)
    b = SimpleNamespace(bbox=(1, 1, 3, 3), accepted=True)
    c = SimpleNamespace(bbox=(1, 1, 3, 3), accepted=True)
    assert backend.closest_debug((0.0, 0.0, 8.0, 4.0), [a, b, c]) is b


def test_threshold_and_heatmap_keep_equal_threshold_pixels():
    levels = np.array([[3, 4, 5]], np.uint8)
    assert backend.gradient_preview(levels, levels, "threshold", 4.0, True).tolist() == [
        [[0, 0, 0], [0, 230, 60], [0, 230, 60]]
    ]
    gray = np.full_like(levels, 92)
    heat = backend.gradient_preview(gray, levels, "heatmap", 4.0, True)
    assert heat[0, 0].tolist() == [30, 30, 30]
    assert heat[0, 1].tolist() != [30, 30, 30]


def test_thumbnail_fit_cover_and_grayscale_view():
    from contour._native.backend import decoded_color, display_gray, thumbnail_size

    assert thumbnail_size((120, 240), (50, 50), False) == (50, 25)
    assert thumbnail_size((120, 240), (50, 50), True) == (100, 50)
    assert thumbnail_size((12, 24), (50, 50), False) == (24, 12)
    gray = np.arange(21, dtype=np.uint8).reshape(3, 7)
    assert np.shares_memory(display_gray(gray), gray)
    assert decoded_color(gray).shape == (3, 7, 3)


def test_export_overlay_preserves_original_and_hole_order():
    import cv2

    from contour.application.processing import DisplaySettings

    image = np.zeros((20, 30), np.uint8)
    outer = PolygonData(1, [(1, 1), (10, 1), (10, 8), (1, 8)])
    settings = DisplaySettings(fill_opacity=0.35, line_width=2, show_vertices=False, show_labels=False)
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    pts = np.asarray(outer.points, np.int32)
    cv2.polylines(canvas, [pts], True, (10, 50, 120), 2, cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts], (10, 50, 120))
    expected = cv2.addWeighted(canvas, 0.35, np.zeros_like(canvas), 0.65, 0.0)
    actual = backend.export_overlay(image, [outer], settings, lambda _: (10, 50, 120))
    np.testing.assert_array_equal(actual, expected)
    assert not image.any()


def test_sem_image_normalization_and_rect_angle_match_native_cv():
    import cv2

    data = np.array([[2000.0, 1500.0, 1000.0]], np.float64)
    assert backend.local_u8(data).tolist() == [[255, 127, 0]]
    points = [(0, 0), (8, 0), (8, 4), (0, 4)]
    assert backend.box_angle(points) == cv2.minAreaRect(np.array(points, np.float32))[2]
    assert backend.box_angle(points[:2]) is None
    assert backend.hit_box(2.5, 3.5, 3.0, 4.0) == (1, 2, 3, 4)


def test_hybrid_filter_preserves_stable_ids_and_rejects_only_large_linear_components():
    mask = np.zeros((12, 80), np.uint8)
    mask[4:6, 1:76] = 255
    hits = [
        PolygonData(i + 1, [], bbox=rect)
        for i, rect in enumerate([(1, 4, 2, 2), (12, 3, 5, 4), (80, 0, 2, 2), (2, 8, 2, 2)])
    ]
    kept = backend.filter_linear_components(hits, mask)
    assert kept == hits[1:]
    parent = PolygonData(81, [])
    merged = backend.merge_branches([parent], kept)
    assert [p.id for p in merged] == [81, 82, 83, 84]
    assert [p.id for p in hits] == [1, 2, 3, 4]
    assert merged[0] is not parent
    assert backend.filter_linear_components(hits, np.zeros_like(mask)) is hits


def test_auxiliary_image_kernels_keep_opencv_boundaries():
    import cv2

    image = np.arange(80, dtype=np.uint8).reshape(8, 10)[:, ::2]
    np.testing.assert_array_equal(backend.derivative_smooth(image, True), cv2.GaussianBlur(image, (3, 3), 0))
    assert backend.derivative_smooth(image, False) is image
    np.testing.assert_array_equal(
        backend.pseudocolor(image, cv2.COLORMAP_TURBO), cv2.applyColorMap(image, cv2.COLORMAP_TURBO)
    )


def test_debug_markers_preserve_colors_and_omit_low_contrast():
    image = np.zeros((30, 30), np.uint8)
    ok = SimpleNamespace(x=5.5, y=6.5, diameter_estimate=6)
    low = SimpleNamespace(x=20, y=20, reject_reason="low_contrast")
    rejected = SimpleNamespace(x=20, y=10, reject_reason="too_small")
    result = backend.via_debug_maps(image, image, (None, None), ([ok], [], [low, rejected]), 5)
    assert result["overlay"][6, 6].tolist() == [0, 140, 0]
    assert result["overlay"][10, 20].tolist() == [0, 0, 178]
    assert result["overlay"][20, 20].tolist() == [0, 0, 0]
    assert result["local_max_dark"] is result["source_gray"]
