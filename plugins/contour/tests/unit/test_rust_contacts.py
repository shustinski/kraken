import numpy as np
import pytest

from contour._native import backend


def test_native_contact_compatibility_metrics():
    assert hasattr(backend, "via_mask_mean")
    patch = np.array([[2, 10], [6, 22]], dtype=np.uint8)
    assert backend.via_mask_mean(patch, np.array([[True, False], [True, False]])) == 4
    assert backend.via_mask_mean(patch, np.zeros((2, 2), dtype=bool)) == 10
    assert backend.via_polarity_contrast((5.0, 11.0, 3.0), "ring_light_ring") == 14
    assert backend.via_candidate_bbox(10.0, 20.0, 5.0) == (8, 18, 5, 5)
    assert backend.via_scales(1.2, 0.8, 0.2) == [0.8, 1.0, 1.2]
    assert backend.via_scales(2.0, 3.0, 0.0) == [1.0]


def test_native_contact_hit_geometry_preserves_half_pixel_and_size_ties():
    assert hasattr(backend, "via_hit_geometry")
    assert backend.via_hit_geometry((10.0, 20.0), (6.0, 8.0), 7.0, "heuristic", [6.0, 8.0]) == (10.5, 20.5, 6.0, 6.0)
    assert backend.via_hit_geometry((10.0, 20.0), (6.0, 8.0), 7.0, "template", []) == (10.0, 20.0, 7.0, 7.0)
    assert backend.via_hit_geometry((0.0, 0.0), (0.0, 0.0), 0.0, "heuristic", []) == (0.5, 0.5, 4.0, 4.0)


def test_native_feedback_rounding_and_missing_measurement():
    assert hasattr(backend, "via_feedback_quantize")
    assert backend.via_feedback_quantize(0.1234, 0.001, "min") == pytest.approx(0.123)
    assert backend.via_feedback_quantize(0.1234, 0.001, "max") == pytest.approx(0.124)
    assert backend.via_feedback_positive(None, None, ()).reason == "measurement_failed"
    assert backend.via_feedback_negative(None, None, [], ()).reason == "measurement_failed"


def test_native_contact_polygon_geometry_and_crop():
    assert hasattr(backend, "via_contact_center")
    assert backend.via_contact_center((1.0, 2.0, 4.0, 8.0), []) == (3.0, 6.0)
    assert backend.via_contact_center((0.0, 0.0, 0.0, 0.0), [(1.0, 3.0), (5.0, 7.0)]) == (3.0, 5.0)
    assert backend.via_contact_square([(1.0, 1.0), (6.0, 7.0)], 4) == (
        [(2, 2), (6, 2), (6, 6), (2, 6)],
        (2, 2, 4, 4),
        16.0,
        16.0,
    )
    image = np.arange(36, dtype=np.uint8).reshape(6, 6)
    assert np.array_equal(backend.via_template_crop(image, (-1.2, 1.2, 5.1, 3.1)), image[1:5, :4])
    assert backend.via_template_crop(image, (0.0, 0.0, 1.0, 1.0)) is None


@pytest.mark.parametrize(
    "value, error", [(float("nan"), ValueError), (float("inf"), OverflowError), (0.2, ZeroDivisionError)]
)
def test_native_feedback_quantize_preserves_numeric_errors(value, error):
    with pytest.raises(error):
        backend.via_feedback_quantize(value, 0.0 if value == 0.2 else 0.01, "min")


def test_native_template_normalization_preserves_shape_filter_and_copy():
    assert hasattr(backend, "via_template_image")
    source = np.arange(12, dtype=np.uint8).reshape(3, 4)
    normalized = backend.via_template_image(source)
    assert np.array_equal(normalized, source)
    assert not np.shares_memory(normalized, source)
    assert backend.via_template_image(np.ones((1, 2), dtype=np.uint8)) is None
    assert backend.via_template_image(np.ones((2,), dtype=np.uint8)) is None
