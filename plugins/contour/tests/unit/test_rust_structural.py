import numpy as np

from contour._native import backend


def test_native_structural_normalization_and_empty_maps():
    assert hasattr(backend, "structural_map")
    assert backend.structural_map(np.empty((0, 0), np.float32), "unit_range", {}).shape == (0, 0)
    assert np.array_equal(
        backend.structural_map(np.ones((3, 3), np.float32), "unit_range", {}), np.zeros((3, 3), np.float32)
    )


def test_native_majority_labels_preserve_low_id_ties():
    assert hasattr(backend, "structural_majority_labels")
    labels = np.array([[1, 1, 2, 2], [1, 1, 2, 2]], np.int32)
    regions = np.array([[2, 3, 4, 0], [3, 2, 4, 5]], np.int32)
    assert np.array_equal(backend.structural_majority_labels(labels, 2, regions), [0, 2, 4])


def test_native_finalize_labels_preserves_neighbor_priority():
    assert hasattr(backend, "structural_finalize_labels")
    markers = np.array(
        [[2, 2, 2, 3, 3], [2, 2, -1, 3, 3], [2, 2, -1, 3, 3], [2, 2, -1, 3, 3], [2, 2, 2, 3, 3]], np.int32
    )
    actual = backend.structural_finalize_labels(markers)
    assert actual[2, 2] == 1
    assert actual[2, 3] == 2


def test_native_structure_tensor_constant_horizontal_gradient():
    assert hasattr(backend, "structural_tensor")
    orientation, coherence = backend.structural_tensor(np.ones((9, 9), np.float32), np.zeros((9, 9), np.float32), 2.0)
    assert np.array_equal(orientation, np.zeros((9, 9), np.float32))
    assert np.array_equal(coherence, np.ones((9, 9), np.float32))


def test_native_hessian_ridge_flat_field_is_empty():
    assert hasattr(backend, "structural_hessian")
    response, orientation = backend.structural_hessian(np.ones((9, 9), np.float32), 1.0)
    assert not np.any(response)
    assert orientation.shape == response.shape


def test_native_ridge_shifts_and_directional_maxima():
    assert hasattr(backend, "structural_shift")
    image = np.arange(9, dtype=np.float32).reshape(3, 3)
    assert np.array_equal(backend.structural_shift(image, 1, 0), [[0, 0, 1], [0, 3, 4], [0, 6, 7]])
    response = np.zeros((5, 5), np.float32)
    response[2, 2] = 5
    out = backend.structural_ridge_nms(response, np.zeros_like(response))
    assert np.count_nonzero(out) == 1 and out[2, 2] == 255


def test_native_structural_hole_fill_keeps_border_connected_background():
    assert hasattr(backend, "structural_fill_holes")
    mask = np.full((9, 9), 255, np.uint8)
    mask[4, 4] = 0
    mask[0, 2] = 0
    out = backend.structural_fill_holes(mask, 2)
    assert out[4, 4] == 255 and out[0, 2] == 0


def test_native_union_find_and_compaction_keep_root_order():
    assert hasattr(backend, "structural_union")
    parent = np.arange(5, dtype=np.int32)
    backend.structural_union(parent, 3, 1)
    backend.structural_union(parent, 1, 4)
    assert backend.structural_find(parent, 4) == 3
    labels = np.array([[1, 2, 4, 0]], np.int32)
    assert np.array_equal(backend.structural_remap(labels, parent), [[2, 1, 2, 0]])


def test_native_farthest_points_keep_first_tie():
    assert hasattr(backend, "structural_farthest")
    points = np.array([[0, 0], [0, 2], [2, 0], [2, 2]], np.int64)
    assert np.array_equal(backend.structural_farthest(points), points[[0, 3]])


def test_native_principal_extremes_keep_single_pixel_and_line():
    assert hasattr(backend, "structural_principal")
    roi = np.zeros((5, 5), bool)
    roi[2, 3] = True
    assert np.array_equal(backend.structural_principal(roi), [[2, 3]])
    roi[:] = False
    roi[1, 1:4] = True
    assert np.array_equal(backend.structural_principal(roi), [[1, 1], [1, 3]])


def test_native_feature_cache_returns_same_instance():
    assert hasattr(backend, "structural_build_features")
    from contour.vision.metal_recovery.features import clear_metal_feature_cache

    clear_metal_feature_cache()
    image = np.full((12, 16), 160, np.uint8)
    first = backend.structural_build_features(image, 1.0, 2.0)
    second = backend.structural_build_features(image.copy(), 1.0, 2.0)
    assert first is second
    assert first.boundary_strength.dtype == np.float32


def test_native_logical_marker_combination_preserves_wide_precedence():
    assert hasattr(backend, "structural_combine_logical")
    ridges = np.zeros((15, 15), np.int32)
    ridges[7, 1:14] = 4
    wide = np.zeros_like(ridges)
    wide[4:11, 4:11] = 7
    combined, kept, dropped = backend.structural_combine_logical(ridges, wide, None, False)
    assert combined[7, 7] == 1 and kept == 0 and dropped == 0


def test_native_geodesic_preserves_logical_seed_ids():
    assert hasattr(backend, "structural_geodesic")
    fg = np.zeros((9, 9), np.uint8)
    fg[4, 3] = 255
    fg[4, 5] = 255
    bg = np.zeros_like(fg)
    bg[1, 1] = 255
    labels = np.zeros_like(fg, dtype=np.int32)
    labels[4, 3] = 7
    labels[4, 5] = 7
    result = backend.structural_geodesic(fg, bg, np.zeros_like(fg, dtype=np.float32), labels)
    assert result[4, 3] == 8 and result[4, 5] == 8


def test_native_consolidation_keeps_empty_inputs_and_statistics():
    assert hasattr(backend, "structural_consolidate")
    from contour.vision.metal_recovery.marker_consolidation import ConsolidationEvidence

    zero = np.zeros((9, 9), np.float32)
    evidence = ConsolidationEvidence(*[zero.copy() for _ in range(10)])
    result = backend.structural_consolidate(
        np.zeros_like(zero, dtype=np.uint8),
        np.zeros_like(zero, dtype=np.uint8),
        evidence,
        True,
        True,
        False,
        False,
        False,
        16,
        4.0,
    )
    assert not np.any(result.combined_labels)
    assert result.stats.combined_logical_count == 0


def test_native_structural_runner_handles_all_variants_and_blank_frame():
    assert hasattr(backend, "structural_run")
    from contour.vision.metal_recovery.structural_watershed import clamped_structural_watershed_config

    for variant in ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14"):
        result = backend.structural_run(
            np.zeros((12, 16), np.uint8), None, clamped_structural_watershed_config(variant=variant), True
        )
        assert not np.any(result.mask) and result.instance_labels.dtype == np.int32


def test_native_structural_run_propagates_configuration_truth_errors():
    import pytest

    class BrokenConfig:
        def __bool__(self):
            raise RuntimeError("configuration error")

    with pytest.raises(RuntimeError, match="configuration error"):
        backend.structural_run(np.full((9, 9), 100, np.uint8), BrokenConfig(), None, False)


def test_native_union_find_rejects_cycles_and_empty_parents():
    import pytest

    with pytest.raises(ValueError, match="Cyclic"):
        backend.structural_find(np.array([1, 0], np.int32), 0)
    with pytest.raises(IndexError):
        backend.structural_find(np.array([], np.int32), 0)
