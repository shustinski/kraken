"""Native vector kernels preserve ring ordering and pixel-coordinate semantics."""

import importlib

import numpy as np
import pytest


def native():
    try:
        return importlib.import_module("contour._native.backend")
    except ImportError:
        pytest.fail("Native vector backend must be built")


def test_collinear_ring_preserves_turns_and_cyclic_seam():
    points = [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
    assert native().vector_remove_collinear(points) == [(2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]


def test_dedupe_does_not_collapse_a_ring_below_three_vertices():
    points = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0)]
    assert native().vector_dedupe(points, 0.35) == points


def test_axis_compression_keeps_turns():
    points = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    assert native().vector_compress_axes(points, 0.5) == [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]


def test_ring_localization_clips_to_image_and_preserves_offset():
    assert native().vector_localize([[(4.0, 5.0), (10.0, 8.0)]], (9, 12), 2) == (
        [[(2.0, 2.0), (8.0, 5.0)]],
        (6, 10),
        (2, 3),
    )


def test_acute_vertex_removal_stops_at_triangle():
    points = [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]
    assert native().vector_remove_acute(points, 100.0) == points[1:]


def test_filled_iou_and_repair_keep_rectangle_pixels():
    rectangle = [(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0)]
    assert native().vector_filled_iou(rectangle, rectangle, (12, 12)) == 1.0
    repaired = native().vector_repair((12, 12), rectangle, None, True, None)
    assert set(repaired) == set(rectangle)
    assert native().vector_repair((0, 12), rectangle, None, True, None) is None


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("strided", [False, True])
def test_instance_order_offsets_and_polygon_ids(dtype, strided):
    from contour.application.processing import ContourExtractionSettings

    labels = np.zeros((30, 80 if strided else 40), dtype=dtype)
    if strided:
        labels = labels[:, ::2]
    labels[3:12, 20:30] = 7
    labels[15:25, 2:12] = 2
    settings = ContourExtractionSettings(min_area=0, min_perimeter=0, epsilon=0)
    result = native().vector_extract_instances(labels, settings)
    assert [polygon.id for polygon in result] == [1, 2]
    assert [polygon.bbox for polygon in result] == [(2, 15, 10, 10), (20, 3, 10, 9)]
    assert [polygon.parent_id for polygon in result] == [None, None]
    assert set(result[0].points) == {(2.0, 15.0), (2.0, 24.0), (11.0, 24.0), (11.0, 15.0)}


def test_native_width_samples_medial_axis_of_rectangle():
    contour = np.array([[[5, 5]], [[14, 5]], [[14, 34]], [[5, 34]]], dtype=np.int32)
    assert native().vector_width(np.zeros((40, 20), dtype=np.uint8), contour, 20.0) == (10.0, "dt_medial_percentile")


def test_native_debug_keeps_rejection_reason_priority():
    from contour.application.processing import ContourExtractionSettings

    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:15, 5:15] = 255
    config = ContourExtractionSettings(min_area=1000, min_perimeter=1000, epsilon=0)
    result = native().vector_debug(mask, config, [])
    assert len(result) == 1
    assert result[0].reason == "min_area"
    assert not result[0].accepted


def test_native_mask_conversion_preserves_hole_parent():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[3:28, 3:28] = 255
    mask[10:20, 10:20] = 0
    result = native().vector_mask_polygons(mask, (100, 200))
    assert len(result) == 2
    assert result[0].bbox == (103, 203, 25, 25)
    assert result[1].is_hole and result[1].parent_id == result[0].id


def test_native_region_conversion_keeps_nested_island():
    from contour.domain import PolygonData

    root = PolygonData(id=1, points=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)])
    hole = PolygonData(id=2, parent_id=1, is_hole=True, points=[(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)])
    island = PolygonData(id=3, parent_id=2, points=[(8.0, 8.0), (12.0, 8.0), (12.0, 12.0), (8.0, 12.0)])
    region = native().vector_region({1: root, 2: hole, 3: island}, [1, 2, 3])
    assert region.area == 316.0
    result = native().vector_shapely_polygons(region)
    assert len(result) == 3
    assert sum(polygon.is_hole for polygon in result) == 1


def test_native_brush_boolean_empty_base_and_subtraction():
    from shapely.geometry import Polygon

    square = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    result, error = native().vector_boolean(Polygon(), square, False)
    assert error is None and result.equals(square)
    result, error = native().vector_boolean(square, square, True)
    assert error is None and result.is_empty


def test_native_antialias_grade_preserves_fallback_and_clamping():
    assert native().vector_antialias_grade(None) == 1
    assert native().vector_antialias_grade("invalid") == 1
    assert native().vector_antialias_grade(10**100) == 5


def test_native_densify_keeps_original_segment_endpoints():
    assert native().vector_densify([(0.0, 0.0), (6.0, 0.0), (6.0, 0.0)], 2.0) == [
        (0.0, 0.0),
        (2.0, 0.0),
        (4.0, 0.0),
        (6.0, 0.0),
    ]
