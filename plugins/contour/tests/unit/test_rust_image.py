import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.fast


def test_binary_two_nonzero_levels_and_strided_roi():
    from contour._native.backend import binary_mask

    image = np.array([[0, 1, 30, 2], [30, 1, 30, 1]], dtype=np.uint8)
    np.testing.assert_array_equal(binary_mask(image[:, 1::2]), np.full((2, 2), 255, dtype=np.uint8))
    np.testing.assert_array_equal(binary_mask(image), cv2.threshold(image, 0, 255, cv2.THRESH_OTSU)[1])


def test_area_filter_keeps_inclusive_limits_and_diagonal_connections():
    from contour._native.backend import component_area

    image = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    result = component_area(image, 2, 2)
    np.testing.assert_array_equal(result, [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 0, 0]])


def test_native_trace_preserves_pending_neighbor_across_cancel():
    from shapely import box

    from contour._native.backend import TraceCursor
    from contour.topology_trace import TraceIndex, TraceObject

    objects = [TraceObject(("M", "f", i), box(i, 0, i + 1, 1)) for i in range(3)]
    cursor = TraceCursor(TraceIndex(objects), objects[0])
    assert cursor.advance(1, None) == ({objects[0].key}, False, False)
    assert cursor.advance(2, lambda: True) == ({objects[0].key}, False, True)
    assert cursor.advance(3, None) == ({o.key for o in objects}, True, False)


def test_valley_support_rejects_wraparound_and_preserves_strided_shape():
    from contour._native.backend import valley_support

    source = np.array([[20, 0, 20, 0, 20, 0, 20, 0, 20, 0]], dtype=np.uint8)[:, ::2]
    source[0, [0, 2]] = 0
    seams = np.full_like(source, 255)
    np.testing.assert_array_equal(valley_support(seams, source, 1, 12, None), [[0, 0, 255, 0, 0]])
    np.testing.assert_array_equal(valley_support(seams, source, 1, 12, 10), np.zeros_like(source))


def test_weak_core_uses_ring_mean_and_rejects_nonuniform_components():
    from contour._native.backend import weak_core

    image = np.zeros((16, 16), np.uint8)
    image[2:6, 2:6] = 110
    image[8:12, 8:12] = 110
    image[8:10, 8:12] = 220
    expected = np.zeros_like(image)
    expected[2:6, 2:6] = 255
    np.testing.assert_array_equal(weak_core(image, 100, 15, 10, 2), expected)


def test_native_pipeline_skips_disabled_steps_and_reports_original_positions():
    from contour._native.backend import apply_pipeline
    from contour.pipeline import PreprocessingPipeline

    steps = [PreprocessingPipeline.create_step(op) for op in ("invert", "median_blur", "invert")]
    steps[1].enabled = False
    calls = []
    image = np.array([[1, 2], [3, 4]], np.uint8)
    result, timings = apply_pipeline(image, steps, lambda index, name, ms: calls.append((index, name)))
    np.testing.assert_array_equal(result, image)
    assert calls == [(0, "invert"), (2, "invert")]
    assert timings["postprocessing_ms"] >= 0


def test_native_pipeline_stops_on_cancel_before_next_step():
    from contour._native.backend import apply_pipeline
    from contour.pipeline import PreprocessingPipeline

    steps = [PreprocessingPipeline.create_step("invert") for _ in range(2)]
    calls = []

    def stop():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        apply_pipeline(np.ones((2, 2), np.uint8), steps, lambda index, *_: calls.append(index), stop)
    assert calls == [0]


def test_metal_rasterization_preserves_islands_and_overlapping_families():
    from types import SimpleNamespace

    from contour._native.backend import metal_raster

    def square(identifier, low, high, parent=None):
        return SimpleNamespace(
            id=identifier,
            parent_id=parent,
            is_hole=parent is not None,
            points=[(low, low), (high, low), (high, high), (low, high)],
            area=(high - low) ** 2,
        )

    image = metal_raster([square(3, 4, 5), square(1, 0, 9), square(2, 2, 7, 1)], (10, 10))
    expected = np.full((10, 10), 255, np.uint8)
    expected[2:8, 2:8] = 0
    expected[4:6, 4:6] = 255
    np.testing.assert_array_equal(image, expected)


def test_metal_instance_filter_preserves_sparse_ids():
    from contour._native.backend import filter_instances

    labels = np.array([[9, 9, 0], [4, 0, 0], [0, 30000000, 30000000]], np.int32)
    filtered, mask = filter_instances(labels, 2)
    assert filtered.dtype == np.int32
    np.testing.assert_array_equal(filtered, [[9, 9, 0], [0, 0, 0], [0, 30000000, 30000000]])
    np.testing.assert_array_equal(mask, [[255, 255, 0], [0, 0, 0], [0, 255, 255]])


def test_directional_bridge_clips_to_occupied_endpoints_and_uses_median():
    from contour._native.backend import directional_bridge

    mask = np.zeros((3, 12), np.uint8)
    mask[1, [1, 2, 6, 7]] = 255
    source = np.zeros_like(mask)
    source[1, 3:6] = [20, 80, 100]
    assert np.array_equal(directional_bridge(mask, source, 2, 81), mask)
    expected = mask.copy()
    expected[1, 3:6] = 255
    np.testing.assert_array_equal(directional_bridge(mask, source, 2, 80), expected)


def test_restore_reference_keeps_exactly_ten_percent_overlap():
    from contour._native.backend import restore_reference

    source = np.zeros((3, 10), np.uint8)
    source[0, :] = source[2, :] = 255
    mask = np.zeros_like(source)
    mask[0, 0] = 255
    expected = mask.copy()
    expected[2, :] = 255
    np.testing.assert_array_equal(restore_reference(mask, source), expected)


@pytest.mark.parametrize("operation", ["crop", "resize", "scale_resize", "canny", "sharpen", "denoise"])
def test_native_image_operations_match_opencv(operation):
    from contour._native.backend import ImageOperation

    image = np.arange(144, dtype=np.uint8).reshape((12, 12))
    expected = {
        "crop": image[2:5, 1:6],
        "resize": cv2.resize(image, (5, 3)),
        "scale_resize": cv2.resize(image, (6, 6)),
        "canny": cv2.Canny(image, 50, 150),
        "sharpen": cv2.addWeighted(image, 2.5, cv2.GaussianBlur(image, (0, 0), 1.0), -1.5, 0.0),
        "denoise": cv2.fastNlMeansDenoising(image, None, 10.0, 7, 21),
    }
    result = ImageOperation(operation)(image, {"x": 1, "y": 2, "width": 5, "height": 3, "scale": 0.5})
    np.testing.assert_array_equal(result, expected[operation])


def test_rim_seed_keeps_thin_border_component_but_drops_unlined_interior():
    from contour._native.backend import rim_seeds

    seeds = np.zeros((14, 14), np.uint8)
    seeds[:2, :2] = 255
    seeds[5:9, 5:9] = 255
    gray = np.zeros_like(seeds)
    expected = seeds.copy()
    expected[5:9, 5:9] = 0
    np.testing.assert_array_equal(rim_seeds(seeds, gray, 100, 1), expected)
    gray[4, 6] = 150
    np.testing.assert_array_equal(rim_seeds(seeds, gray, 100, 1), seeds)


def test_seeded_components_require_three_seed_pixels():
    from contour._native.backend import seeded_components

    image = np.array([[255, 255, 255], [0, 0, 0], [255, 255, 255]], np.uint8)
    seeds = image.copy()
    seeds[2, 2] = 0
    expected = image.copy()
    expected[2] = 0
    np.testing.assert_array_equal(seeded_components(image, seeds, 3), expected)


def test_auto_metal_keeps_snapshot_and_deferred_debug():
    from contour._native.backend import auto_metal
    from contour.vision.metal_recovery.detector import MetalRecoveryConfig

    image = np.zeros((64, 80), dtype=np.uint8)
    result = auto_metal(image, MetalRecoveryConfig(segmentation_strategy="auto"), None, True)
    assert result.params_snapshot["auto_selected_strategy"] == "gradient_watershed"
    assert result.params_snapshot["auto_local_objects"] == []
    assert set(result.debug_images) == {"metal_binary_mask", "metal_filtered_mask"}
    assert result.deferred_debug is not None


def test_jacobi_remains_synchronous_and_preserves_fixed_endpoints():
    from contour._native.backend import random_walker

    image = np.full((1, 5), 80, np.uint8)
    left = np.array([[255, 0, 0, 0, 0]], np.uint8)
    right = left[:, ::-1]
    np.testing.assert_array_equal(random_walker(image, left, right, 90, 1), [[255, 255, 255, 0, 0]])
    with pytest.raises(ValueError):
        random_walker(image, left[:, :2], right, 90, 1)


def test_seed_intensity_span_uses_linear_quantiles_and_noncontiguous_pixels():
    from contour._native.backend import robust_span

    row = np.array([[0, 1, 10, 2, 40, 3, 255, 4]], np.uint8)[:, ::2]
    low, high = np.percentile(row, [1, 99])
    assert robust_span(row) == high - low


def test_boundary_support_keeps_only_regions_lined_by_ridges():
    from contour._native.backend import ridge_regions

    wall = np.zeros((3, 7), np.uint8)
    wall[:, 3] = 255
    ridge = np.zeros_like(wall)
    ridge[:, 2] = 255
    trench = np.zeros_like(wall)
    trench[:, 4] = 255
    result = ridge_regions(wall, ridge, trench, 1, 3)
    assert np.all(result[:, :3] == 255)
    assert not np.any(result[:, 3:])


def test_source_contrast_filter_preserves_parent_and_hole_order():
    from contour._native.backend import contrast_conductors
    from contour.domain import PolygonData

    image = np.zeros((48, 48), np.uint8)
    image[4:20, 4:20] = 150
    parent = PolygonData(id=4, points=[(4, 4), (19, 4), (19, 19), (4, 19)])
    hole = PolygonData(id=5, parent_id=4, is_hole=True, points=[(6, 6), (8, 6), (8, 8), (6, 8)])
    shadow = PolygonData(id=8, points=[(30, 30), (34, 30), (34, 34), (30, 34)])
    assert contrast_conductors([hole, shadow, parent], image, 12.0, None, None) == [hole, parent]


def test_region_median_excludes_child_rings_and_clips_to_source():
    from contour._native.backend import interior_median
    from contour.domain import PolygonData

    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    outer = PolygonData(id=1, points=[(-1, -1), (5, -1), (5, 5), (-1, 5)])
    hole = PolygonData(id=2, points=[(0, 0), (3, 0), (3, 1), (0, 1)])
    assert interior_median(image, outer, [hole]) == 11.5


def test_sem_flatten_and_small_image_denoise_keep_uint8_values():
    from contour._native.backend import sem_denoise, sem_flatten

    gray = np.arange(35, dtype=np.uint8).reshape(5, 7)
    background = cv2.GaussianBlur(gray, (15, 15), 0).astype(np.float32)
    expected = np.clip(gray.astype(np.float32) * (128.0 / np.clip(background, 1.0, 255.0)), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(sem_flatten(gray, 0.04), expected)
    np.testing.assert_array_equal(sem_denoise(gray, "high"), cv2.GaussianBlur(gray, (5, 5), 0))


def test_sem_sauvola_uniform_black_uses_strict_comparison():
    from contour._native.backend import sem_sauvola

    gray = np.zeros((32, 24), dtype=np.uint8)
    assert not sem_sauvola(gray, 6, 0.12, True).any()
    assert not sem_sauvola(gray, 6, 0.12, False).any()


def test_sem_selection_keeps_hierarchy_and_drops_holes_of_excessive_ratio():
    from contour._native.backend import sem_select
    from contour.vision.contour_extraction.extractor import SemContourConfig
    from contour.vision.schemas import HierarchicalComponent

    points = [(1, 1), (15, 1), (15, 15), (1, 15)]
    outer = HierarchicalComponent(4, 3, None, 0, False, points, 196, (1, 1, 15, 15))
    hole = HierarchicalComponent(5, 4, 4, 1, True, [(2, 2), (8, 2), (8, 8)], 18, (2, 2, 7, 7))
    cfg = SemContourConfig(min_inner_hole_area=5, max_hole_area_ratio=0.1)
    selected = sem_select([outer, hole], (20, 20), cfg)
    assert [(c.id, c.parent_id, c.source_strategy) for c in selected] == [
        (4, None, "sem_filled_mask"),
        (5, 4, "sem_filled_mask"),
    ]
    assert (
        len(sem_select([outer, hole], (20, 20), SemContourConfig(min_inner_hole_area=5, max_hole_area_ratio=0.05))) == 1
    )


def test_perimeter_filter_uses_external_contours_not_pixel_count():
    from contour._native.backend import component_perimeter

    mask = np.zeros((15, 15), np.uint8)
    mask[1:4, 1:4] = 255
    mask[6, 1:10] = 255
    expected = np.zeros_like(mask)
    expected[1:4, 1:4] = 255
    np.testing.assert_array_equal(component_perimeter(mask, 8, 8), expected)


def test_native_normalize_handles_bool_nan_constant_and_negative_span():
    from contour._native.backend import normalize_u8

    np.testing.assert_array_equal(normalize_u8(np.array([False, True])), [0, 255])
    np.testing.assert_array_equal(normalize_u8(np.array([-5.0, np.nan, 5.0])), [0, 127, 255])
    assert not normalize_u8(np.full((3, 3), 80, np.int16)).any()


def test_segmentation_cache_counts_labels_debug_and_rejects_oversize(monkeypatch):
    from contour.vision.metal_recovery import pipeline_stages as stages

    monkeypatch.setattr(stages, "_SEGMENTATION_CACHE", {})
    monkeypatch.setattr(stages, "_SEGMENTATION_CACHE_MAX_BYTES", 256)
    gray = np.zeros((8, 8), np.uint8)
    debug = np.zeros_like(gray)
    labels = gray.astype(np.int32)
    entry = stages._SegmentationStageCache(gray=gray, instance_labels=labels, extra_debug={"a": debug, "b": debug})
    stages._store_cache_entry(("x", "s"), entry)
    assert not stages._SEGMENTATION_CACHE


def test_lowering_component_limit_recovers_original_labels(monkeypatch):
    from contour.vision.metal_recovery import pipeline_stages as stages
    from contour.vision.metal_recovery import structural_watershed as structural
    from contour.vision.metal_recovery.segmentation import MetalSegmentationConfig

    monkeypatch.setattr(stages, "_SEGMENTATION_CACHE", {})
    labels = np.zeros((16, 16), np.int32)
    labels[2:4, 2:4] = 1
    labels[7:13, 7:13] = 2
    image = (labels > 0).astype(np.uint8) * 255
    frame = structural.StructuralWatershedResult(mask=image, instance_labels=labels)
    monkeypatch.setattr(structural, "run_structural_watershed", lambda *_: frame)
    cfg = MetalSegmentationConfig(
        segmentation_strategy="structural_watershed", structural_variant="s5", min_component_area=8
    )
    first = stages.build_metal_segmentation_mask_staged(image, cfg, include_debug=False)
    assert first.instance_labels[2, 2] == 0
    cfg.min_component_area = 2
    second = stages.build_metal_segmentation_mask_staged(image, cfg, include_debug=False)
    np.testing.assert_array_equal(second.instance_labels, labels)
    assert first.instance_labels[2, 2] == 0


def test_autotune_candidate_window_is_stable_for_equal_masks():
    from contour._native.backend import rank_masks
    from contour.pipeline import PreprocessingPipeline

    configs = [{"steps": [], "ordinal": n} for n in range(16)]
    image = np.zeros((16, 20), np.uint8)
    image[2:6, 1:3] = 255
    retained, total = rank_masks(image, image, configs, PreprocessingPipeline)
    assert total == len(configs)
    assert [row["config"]["ordinal"] for row in retained] == list(range(12))


def test_component_measurements_clip_to_one_pixel_regions():
    from contour._native.backend import component_stats

    image = np.zeros((10, 10), np.uint8)
    image[0, 0] = 255
    image[2:5, 2:5] = 255
    assert component_stats(image) == (2, [1.0, 9.0], [0.0, 8.0])


def test_minimum_contrast_uses_half_level_median():
    from contour._native.backend import minimum_contrast

    image = np.array([[4, 5], [20, 21]], np.uint8)
    mask = np.array([[0, 0], [255, 255]], np.uint8)
    np.testing.assert_array_equal(minimum_contrast(image, mask, False, 16.0), [[0, 0], [0, 255]])


def test_presence_uniform_field_has_no_spatial_evidence():
    from contour._native.backend import metal_presence

    assert metal_presence(np.full((20, 22), 70, np.uint8), 0.0) == (False, 0.0, 0.0, 0.0, 8.0)


def test_native_resampling_restores_conflicting_markers_in_groove_order():
    from contour._native import backend
    from contour.vision.metal_recovery.gradient_watershed import ConductorSeeds

    image = np.zeros((41, 1301), np.uint8)
    core = image.copy()
    groove = image.copy()
    core[:, 3:6] = 255
    groove[:, 5] = 255
    seeds = ConductorSeeds(image, core, groove, 5.0)
    working, _, reduced = backend.working_image(image, seeds, 640)
    assert working.shape == (20, 640)
    assert reduced.any()
    restored = backend.restore_seeds(np.zeros_like(working), seeds)
    assert np.all(restored[:, 3:5] == 255)
    assert not restored[:, 5].any()
    assert not image.any()


def test_native_relief_keeps_signed_dips():
    from contour._native.backend import boundary_relief

    image = np.full((11, 11), 120, np.uint8)
    image[3, 3], image[7, 7] = 10, 240
    output = boundary_relief(image, 2.0)
    assert output.dtype == np.float32
    assert output[3, 3] < 0 < output[7, 7]


def test_via_merge_uses_larger_radius_and_original_order_for_ties():
    from contour._native.backend import merge_hits
    from contour.vision.schemas import ViaHit

    hits = [ViaHit(x, 0.0, d, d, 20.0, "template") for x, d in ((-3, 4), (4, 5), (5, 4), (50, 40))]
    result = merge_hits(hits)
    assert result == [hits[0], hits[2], hits[3]]
    assert result[0] is hits[0]


def test_output_conversion_preserves_parent_and_rounded_box():
    from types import SimpleNamespace

    from contour._native.backend import output_polygons
    from contour.vision.schemas import ViaHit

    part = SimpleNamespace(points=[(0, 0), (4, 0), (4, 4)], is_hole=True, parent_id=9)
    (polygon,) = output_polygons([part], "polygon", "conductor")
    assert polygon.parent_id == 9 and polygon.is_hole and polygon.area == 8.0
    (via,) = output_polygons([ViaHit(0.0, 3.0, 5.0, 5.0, 101.0, "template")], "box", None)
    assert via.points == [(-2, 0), (3, 0), (3, 5), (-2, 5)]
    assert via.recognition_score == 100.0


def test_reference_stats_samples_rgb_and_preserves_color_order():
    from contour._native.backend import reference_stats

    image = np.zeros((90, 80, 4), np.uint8)
    image[10:80] = (0, 0, 255, 50)
    mask = image[:, :, 2].copy()
    stats = reference_stats(image, mask)
    assert stats["selected_colors"] == [{"rgb": [255, 0, 0], "enabled": True}]
    assert stats["color_distance"] == 255.0
    assert stats["color_deltas"] == [8, 16, 24]
    assert stats["threshold_values"] == [0, 38, 76]


def test_display_array_channels_first_and_nonfinite_coverage():
    from contour._native.backend import display_array

    image = np.zeros((3, 5, 9), np.float32)
    image[:, 1, 2] = [np.inf, np.nan, 0.5]
    actual = display_array(image)
    assert actual.shape == (5, 9, 3)
    assert actual.flags.c_contiguous
    assert actual[1, 2].tolist() == [255, 0, 127]
    assert np.isnan(image[1, 1, 2])


def test_stitch_rejects_self_crossing_with_original_command_index():
    import pytest

    from contour._native.backend import stitch_geometries
    from contour.domain import PolygonData
    from contour.infrastructure.stitch_cif import CifStitchError
    from contour.serializers_parts.split_linked_polygon_rings import _split_linked_polygon_rings

    polygon = PolygonData(1, [(0, 0), (8, 8), (8, 0), (0, 8)])
    with pytest.raises(CifStitchError) as error:
        stitch_geometries([polygon], [7], _split_linked_polygon_rings)
    assert error.value.code == "ambiguous_topology"
    assert error.value.command_index == 7


def test_gray_view_and_seed_intensity_split():
    from contour._native import backend

    data = np.array([[5, 5, 60, 60, 250, 250]], np.uint8)
    gray = backend.gray_u8(data[..., None])
    assert np.shares_memory(gray, data)
    assert backend.class_limits(gray) == (5.0, 60.0)
    assert backend.class_limits(np.empty((0, 1), np.uint8)) == (0.0, 0.0)


def test_template_replacement_recomputes_only_the_changed_cache_entry(monkeypatch):
    from contour.application.processing import ContourExtractionSettings
    from contour.application.use_cases.processing._core_parts.build_modern_via_vectorization import (
        _build_modern_via_vectorization_mask,
    )
    from contour.application.use_cases.processing._core_parts.module_state import _VIA_DETECTION_CACHE
    from contour.vision.via_detection import template_detector
    from contour.vision.via_detection.result import DetectionResult

    inputs = []

    def capture(gray, config):
        inputs.append(config.templates[0].copy())
        return [], gray.shape

    monkeypatch.setattr(template_detector, "detect_vias_template_raw", capture)
    monkeypatch.setattr(template_detector, "score_vias_template_raw", lambda *_: DetectionResult("template", []))
    _VIA_DETECTION_CACHE.clear()
    try:
        for i in [1, 1, 2]:
            settings = ContourExtractionSettings(via_search_mode="template", via_template_images=[[[i, 0], [0, 1]]])
            _build_modern_via_vectorization_mask(np.zeros((20, 20), np.uint8), settings)
        assert [int(a[0, 0]) for a in inputs] == [1, 2]
    finally:
        _VIA_DETECTION_CACHE.clear()


def test_modern_via_raster_uses_diameter_or_box_fallback():
    from types import SimpleNamespace

    import cv2

    from contour._native.backend import raster_detections

    hits = [
        SimpleNamespace(x=3.5, y=5.5, diameter_estimate=5.0, bbox=(0, 0, 13, 19)),
        SimpleNamespace(x=11.0, y=7.0, diameter_estimate=0.0, bbox=(0, 0, 7, 3)),
    ]
    expected = np.zeros((16, 16), np.uint8)
    cv2.ellipse(expected, (4, 6), (2, 2), 0.0, 0.0, 360.0, 255, -1, cv2.LINE_8)
    cv2.ellipse(expected, (11, 7), (3, 1), 0.0, 0.0, 360.0, 255, -1, cv2.LINE_8)
    np.testing.assert_array_equal(raster_detections(expected.shape, hits), expected)


def test_separator_stage_with_sparse_ids_and_sequential_merges():
    from contour._native import backend

    graph = np.array([[0, 1, 1, 2, 3, 3, 3]], np.int32)
    np.testing.assert_array_equal(backend.graph_absorb_regions(graph, 3), [[0, 1, 1, 1, 1, 1, 1]])
    sparse = np.array([[0, 17, 17, 0, 123456]], np.int32)
    np.testing.assert_array_equal(backend.graph_absorb_regions(sparse, 2), [[0, 1, 1, 0, 2]])
    blank = np.zeros((7, 9), bool)
    labels, thin = backend.separator_partition(blank, 4, 3)
    np.testing.assert_array_equal(labels, np.ones(blank.shape, np.int32))
    assert not thin.any()
