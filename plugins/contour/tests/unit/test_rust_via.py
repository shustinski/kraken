from types import SimpleNamespace

import pytest

from contour._native import backend


def test_native_template_nms_keeps_order_and_variable_radius_boundary():
    assert hasattr(backend, "via_template_nms")
    assert backend.via_template_nms([(0.0, 0.0, 5, 5), (7.0, 0.0, 5, 5), (8.0, 0.0, 5, 5)]) == [0, 2]


def test_native_seed_grid_strict_distance_and_row_major_order():
    assert hasattr(backend, "via_grid_points")
    assert backend.via_grid_points([(0, 5), (0, 0), (0, 0), (0, 4), (10, 10)], 5, 20, 20) == [(0, 0), (0, 5), (10, 10)]


def test_native_detection_suppression_preserves_hard_rejections():
    assert hasattr(backend, "via_detection_nms")
    rows = [(0.0, 0.0, 70.0, False), (0.0, 0.0, 80.0, True), (1.0, 0.0, 90.0, False), (6.0, 0.0, 60.0, False)]
    assert backend.via_detection_nms(rows, 5.0, False) == [2, 1, 3]
    assert backend.via_detection_nms(rows, 5.0, True) == [1, 2]


def test_native_iou_suppression_orders_survivors_spatially():
    assert hasattr(backend, "via_iou_nms")
    rows = [(20.0, 10.0, 4.0, 4.0, 80.0), (0.0, 0.0, 4.0, 4.0, 70.0), (0.0, 0.0, 4.0, 4.0, 60.0)]
    assert backend.via_iou_nms(rows, 0.5) == ([1, 0], [2])


def test_native_candidate_score_keeps_config_weights():
    from contour.vision.via_detection.config import HeuristicViaDetectorConfig

    assert hasattr(backend, "via_candidate_score")
    feature = SimpleNamespace(
        contrast=20.0,
        edge_snr=2.8,
        prominence=25.0,
        diameter=8.0,
        compactness=1.0,
        circularity=1.0,
        border_imbalance=0.0,
    )
    metrics = backend.via_candidate_score(feature, HeuristicViaDetectorConfig(), [8], 0.0)
    assert metrics["final_score"] == pytest.approx(100.0)
    assert metrics["contribution_contrast"] == 25.0
    assert list(metrics)[:3] == ["normalized_contrast", "normalized_prominence", "normalized_size"]


def test_native_template_peaks_keep_threshold_order_and_debug_limit():
    import numpy as np

    assert hasattr(backend, "via_template_peaks")
    response = np.zeros((11, 11), np.float32)
    response[1, 1] = 0.9
    response[7, 7] = 0.4
    rows = backend.via_template_peaks(response, 5, 5, 0.8, 3, 1)
    assert rows[0][:4] == (3.5, 3.5, 1, 1)
    assert rows[0][6] == pytest.approx(90.0, abs=1e-4)
    assert rows[1][:4] == (9.5, 9.5, 7, 7)
    assert len(rows) == 2


def test_native_template_raw_finds_exact_patch():
    import numpy as np

    from contour.vision.via_detection.config import TemplateViaDetectorConfig

    assert hasattr(backend, "via_template_raw")
    template = np.array([[10, 40, 90], [20, 80, 30], [5, 50, 100]], np.uint8)
    image = np.zeros((15, 15), np.uint8)
    image[5:8, 7:10] = template
    rows, shape = backend.via_template_raw(
        image, TemplateViaDetectorConfig(templates=[template], scale_min=1.0, scale_max=1.0, min_correlation=0.95)
    )
    best = max(rows, key=lambda row: row[6])
    assert shape == (15, 15)
    assert best[:4] == (8.5, 6.5, 7, 5)
    assert best[6] == pytest.approx(100.0, abs=0.001)


def test_native_component_seeds_preserve_plateau_center():
    import cv2
    import numpy as np

    assert hasattr(backend, "via_component_seeds")
    response = np.zeros((12, 12), np.uint8)
    response[2:4, 4:6] = 200
    _, labels, stats, centroids = cv2.connectedComponentsWithStats((response > 0).astype(np.uint8), connectivity=8)
    assert backend.via_component_seeds(response, labels, stats, centroids) == [(2, 4)]


def test_native_intensity_component_selection_keeps_limits():
    import numpy as np

    assert hasattr(backend, "via_intensity_components")
    stats = np.array([[0, 0, 20, 20, 400], [2, 2, 5, 5, 25], [0, 0, 20, 1, 20]], np.int32)
    centroids = np.array([[10.0, 10.0], [4.0, 4.0], [9.5, 0.0]], np.float64)
    assert backend.via_intensity_components(stats, centroids, 6, 6) == ([(4, 4)], [0, 255, 0])


def test_native_template_scoring_preserves_diameter_override_and_threshold():
    from contour.vision.via_detection.config import TemplateViaDetectorConfig
    from contour.vision.via_detection.template_detector import TemplateRawMatch

    assert hasattr(backend, "via_score_template")
    raw = [TemplateRawMatch(4.0, 4.0, (2, 2, 5, 5), 90.0, 5.0), TemplateRawMatch(20.0, 4.0, (18, 2, 5, 5), 20.0, 5.0)]
    accepted, below, count = backend.via_score_template(
        raw, TemplateViaDetectorConfig(templates=[], min_correlation=0.8, output_diameters=[9.0])
    )
    assert len(accepted) == 1 and len(below) == 1 and count == 1
    assert accepted[0].diameter_estimate == 9.0
    assert accepted[0].score == 90.0


def test_native_local_structure_zero_and_uniform_gradients():
    import numpy as np

    assert hasattr(backend, "via_local_structure")
    zero = np.zeros((15, 15), np.float32)
    assert backend.via_local_structure((zero, zero, zero), (7.0, 7.0), 6.0, 10.0) == (0.0, 0.0, 0.0)
    one = np.ones_like(zero)
    coherence, snr, sharpness = backend.via_local_structure((one, zero, one), (7.0, 7.0), 6.0, 10.0)
    assert coherence == pytest.approx(1.0, abs=1e-6)
    assert snr == pytest.approx(1 / 3)
    assert sharpness == pytest.approx(0.025)


def test_native_segmentation_threshold_keeps_seed_clamp():
    import numpy as np

    from contour.vision.via_detection.config import HeuristicViaDetectorConfig

    assert hasattr(backend, "via_segment_binary")
    patch = np.full((9, 9), 100, np.uint8)
    patch[3:6, 3:6] = 200
    config = HeuristicViaDetectorConfig()
    mask, threshold = backend.via_segment_binary(patch, (200.0, 100.0, 100.0), "bright", config, True)
    assert threshold == 151.0
    assert np.count_nonzero(mask) == 9


def test_native_weighted_center_and_empty_mask_fallback():
    import numpy as np

    assert hasattr(backend, "via_refine_center")
    patch = np.array([[0, 0, 0], [0, 20, 40], [0, 0, 0]], np.uint8)
    mask = patch > 0
    assert backend.via_refine_center(patch, mask, 0.0, 0.0, 0.0, "bright") == pytest.approx((5 / 3, 1.0))
    assert backend.via_refine_center(patch, np.zeros_like(mask), 2.0, 3.0, 0.0, "bright") == (2.0, 3.0)


def test_native_annulus_masks_keep_exact_boundaries():
    import numpy as np

    assert hasattr(backend, "via_annulus_masks")
    center, inner, outer = backend.via_annulus_masks((7, 7), 3, 3, 4.0)
    assert center.dtype == np.bool_ and np.count_nonzero(center) == 1
    assert inner[3, 4] and not inner[3, 3]
    assert outer[3, 5] and not outer[3, 4]


def test_native_segment_candidate_keeps_rejection_reason():
    import numpy as np

    from contour.vision.via_detection.config import HeuristicViaDetectorConfig

    assert hasattr(backend, "via_segment_candidate")
    segment, rejection = backend.via_segment_candidate(
        np.full((15, 15), 200, np.uint8), (7, 7), (6, (10, 20)), "bright", HeuristicViaDetectorConfig(), True
    )
    assert segment is None
    assert rejection.reject_reason == "hard:low_contrast"
    assert (rejection.x, rejection.y) == (17.0, 27.0)


def test_native_score_one_preserves_outside_and_rejection():
    import numpy as np

    from contour.vision.via_detection.config import HeuristicViaDetectorConfig

    assert hasattr(backend, "via_score_one")
    patch = np.full((15, 15), 200, np.uint8)
    gradient = np.zeros_like(patch, dtype=np.float32)
    args = (patch, -1, 7, 6, (0, 0), "bright", HeuristicViaDetectorConfig(), gradient, gradient, gradient, [6], True)
    assert backend.via_score_one(args[0], args[1:5], args[5], args[6], args[7:10], (args[10], args[11])) is None
    args = (patch, 7, 7, 6, (0, 0), "bright", HeuristicViaDetectorConfig(), gradient, gradient, gradient, [6], True)
    assert (
        backend.via_score_one(args[0], args[1:5], args[5], args[6], args[7:10], (args[10], args[11])).reject_reason
        == "hard:low_contrast"
    )


def test_native_via_size_helpers_preserve_fixed_limits_and_invalid_empty():
    from contour.application.processing import ContourExtractionSettings

    assert hasattr(backend, "via_size_limits")
    config = ContourExtractionSettings(via_size_mode="fixed", fixed_via_widths=[4, 8], fixed_via_heights=[6, 10])
    assert backend.via_size_limits(config, 8) == pytest.approx((1.8, 13.2, 2.7, 16.5))
    assert backend.via_candidate_radii(config, 8) == [2, 4]
    config.fixed_via_widths = [0]
    with pytest.raises(ValueError):
        backend.via_size_limits(config, 8)


def test_native_via_rejects_mismatched_gradient_shapes_without_panic():
    import numpy as np

    with pytest.raises(ValueError, match="shape"):
        backend.via_local_structure(
            (np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32), np.zeros((4, 4), np.float32)),
            (1.0, 1.0),
            3.0,
            10.0,
        )


def test_native_component_seed_rejects_out_of_range_labels_without_panic():
    import numpy as np

    with pytest.raises(ValueError, match="label"):
        backend.via_component_seeds(
            np.zeros((2, 2), np.uint8),
            np.full((2, 2), 5, np.int32),
            np.zeros((1, 5), np.int32),
            np.zeros((1, 2), np.float64),
        )


def test_native_binary_detection_keeps_components_and_background():
    import numpy as np

    assert hasattr(backend, "via_binary_components")
    mask = np.zeros((30, 30), np.uint8)
    mask[4:9, 5:10] = 255
    foreground, parts = backend.via_binary_components(mask, (4.0, 8.0), (0.35, 2.0), (0.25, 4.0), 0.0)
    assert np.array_equal(mask, foreground)
    assert len(parts) == 1 and parts[0].bbox == (5, 4, 5, 5)
    assert backend.via_looks_binary(mask)
    assert not backend.via_looks_binary(np.empty((0, 0), np.uint8))


def test_native_heuristic_orchestration_and_analysis():
    import numpy as np

    from contour.vision.via_detection.config import HeuristicViaDetectorConfig

    assert hasattr(backend, "via_detect_heuristic")
    cfg = HeuristicViaDetectorConfig(diameter_min=4, diameter_max=8)
    mask = np.zeros((30, 30), np.uint8)
    mask[4:9, 5:10] = 255
    result = backend.via_detect_heuristic(mask, cfg)
    assert result.method == "heuristic_binary" and len(result.accepted) == 1
    assert backend.via_analyze_centers(np.zeros((2, 2), np.uint8), [(1.0, 1.0)], cfg) == [None]
    cfg.polarity = "auto"
    cfg.bright_range_enabled = False
    cfg.dark_range_enabled = True
    assert backend.via_hypotheses(cfg) == ["dark"]


def test_native_percentile_preserves_empty_and_float32_rounding():
    import numpy as np

    assert hasattr(backend, "via_percentile")
    assert backend.via_percentile(np.array([], np.uint8), 50.0) == 0.0
    assert backend.via_percentile(np.array([0, 1, 2, 3], np.uint8), 50.0) == 1.5
    values = np.array([0.1, 0.2, 0.3], np.float32)
    assert backend.via_percentile(values, 60.0) == float(
        np.float32(float(values[1]) + (float(values[2]) - float(values[1])) * 0.2)
    )
