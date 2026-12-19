import numpy as np

from contour._native import backend


def test_agglomeration_parameter_groups_preserve_partition():
    partition, operations, stopped = backend.graph_agglomerate(
        3,
        (np.array([1, 2]), np.array([2, 3]), np.array([0.9, 0.8]), np.array([0.1, 0.9])),
        ("average", 0.0, None, 10, None),
        None,
    )
    np.testing.assert_array_equal(partition, [0, 1, 1, 2])
    assert operations == 1
    assert not stopped


def test_native_label_debug_matches_numpy_overflow_and_negative_labels():
    import cv2

    labels = np.array([[0, 1, -1], [2**30, -(2**30), 2147483647]], dtype=np.int32)
    for boundaries in [False, True]:
        hsv = np.zeros((*labels.shape, 3), np.uint8)
        hsv[:, :, 0] = ((labels * 37) % 180).astype(np.uint8)
        hsv[:, :, 1] = 255
        hsv[:, :, 2] = np.where(labels > 0, 220, 0).astype(np.uint8)
        if boundaries:
            hsv[labels < 0] = (0, 0, 255)
        np.testing.assert_array_equal(
            backend.metal_label_overlay(labels, boundaries), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        )
    np.testing.assert_array_equal(
        backend.metal_label_preview(labels), ((labels.astype(np.uint64) * 37) % 251).astype(np.uint8)
    )


def test_native_gradient_field_preserves_opencv_bytes():
    import cv2

    rng = np.random.default_rng(62)
    x = rng.normal(size=(21, 35)).astype(np.float32)
    y = rng.normal(size=x.shape).astype(np.float32)
    magnitude = cv2.magnitude(x, y)
    angle = cv2.phase(x, y, angleInDegrees=True)
    hsv = np.empty((*x.shape, 3), np.uint8)
    hsv[:, :, 0] = np.clip(angle * 0.5, 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.clip(magnitude * (255.0 / float(magnitude.max())), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(backend.metal_gradient_field(x, y), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    assert backend.metal_gradient_field(x[:0], y[:0]).shape == (0, 0, 3)


def test_native_orientation_seed_and_separator_arrays():
    import cv2

    orientation = np.array([[-3.1, -0.5, 0, 0.6, 4.2]], np.float32)
    coherence = np.array([[0, 0.2, 0.5, 1, 1.2]], np.float32)
    hsv = np.empty((*orientation.shape, 3), np.uint8)
    hsv[:, :, 0] = np.clip(np.mod(orientation, np.pi) * (179.0 / np.pi), 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.clip(coherence * 255.0, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(
        backend.metal_orientation_overlay(orientation, coherence), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    )
    np.testing.assert_array_equal(
        backend.metal_seed_fallback(coherence, 0.5), (coherence >= 0.5).astype(np.uint8) * 255
    )
    selected = np.array([[True, True, False]])
    projected = np.array([[False, True, True]])
    summary = backend.metal_separator_summary(selected, projected)
    np.testing.assert_array_equal(summary["remaining"], [[255, 0, 0]])
    assert summary["selected_pixels"] == 2
    assert summary["projected_pixels"] == 2
    assert summary["remaining_pixels"] == 1
    assert backend.metal_seed_classes(selected, projected)
    assert not backend.metal_seed_classes(selected, np.zeros_like(projected))


def test_native_label_overlay_empty_and_negative_only():
    for labels in [np.empty((0, 3), np.int32), np.full((2, 3), -1, np.int32)]:
        for boundaries in [False, True]:
            np.testing.assert_array_equal(
                backend.metal_label_overlay(labels, boundaries), np.zeros((*labels.shape, 3), np.uint8)
            )
