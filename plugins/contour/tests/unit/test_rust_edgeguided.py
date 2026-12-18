import numpy as np

from contour._native import backend


def test_native_edgeguided_preserves_zero_correction_threshold():
    assert hasattr(backend, "pipeline_edge_operation")
    image = np.array([[0, 100, 200], [255, 20, 220]], np.uint8)
    result = backend.pipeline_edge_operation(
        image, "edge_guided_threshold", {"threshold_mode": "manual", "threshold": 127, "correction_radius": 0}
    )
    assert np.array_equal(result, [[0, 0, 255], [255, 0, 255]])


def test_native_gamma_identity_and_parameter_coercion():
    assert hasattr(backend, "pipeline_edge_operation")
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert np.array_equal(backend.pipeline_edge_operation(image, "gamma", {"gamma": "1.0"}), image)


def test_native_color_entries_preserves_validation_and_order():
    assert hasattr(backend, "pipeline_color_entries")
    entries = [{"rgb": [300, -2, "30"], "enabled": False}, {"rgb": [1, 2, "bad"]}, None, {"rgb": (4, 5, 6)}]
    assert backend.pipeline_color_entries({"selected_colors": entries}) == [
        {"rgb": [255, 0, 30], "enabled": False},
        {"rgb": [4, 5, 6], "enabled": True},
    ]
