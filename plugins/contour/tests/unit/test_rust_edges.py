import numpy as np

from contour._native import backend


def test_native_edge_methods_keep_empty_and_constant_shapes():
    assert hasattr(backend, "edge_map")
    for method in (
        "sobel",
        "scharr",
        "laplacian",
        "log",
        "auto_canny",
        "structured",
        "ridge",
        "phase_congruency",
        "combined",
    ):
        assert backend.edge_map(np.empty((0, 0), np.uint8), method, {}).shape == (0, 0)
        result = backend.edge_map(np.full((16, 16), 100, np.uint8), method, {})
        assert result.dtype == np.uint8 and result.shape == (16, 16)


def test_native_conductor_helpers_preserve_constant_columns():
    assert hasattr(backend, "conductor_helper")
    source = np.array([[10, 20], [10, 40]], np.uint8)
    assert np.array_equal(backend.conductor_helper(source, "normalize_columns", {}), [[0, 0], [0, 255]])
    assert np.array_equal(
        backend.conductor_helper(np.full((2, 2), 10, np.uint8), "normalize_columns", {}), np.full((2, 2), 10, np.uint8)
    )


def test_native_conductor_configuration_and_intensity_union():
    from contour.application.processing import ContourExtractionSettings

    assert hasattr(backend, "conductor_expected_span")
    config = ContourExtractionSettings(
        fixed_via_widths=[6],
        fixed_via_heights=[8],
        min_via_width=0,
        min_via_height=0,
        max_via_width=None,
        max_via_height=None,
    )
    assert backend.conductor_expected_span(config) == 7
    a = np.array([[0, 120], [240, 60]], np.uint8)
    b = np.array([[150, 0], [30, 0]], np.uint8)
    assert np.array_equal(backend.conductor_intensity_mask([a, b], 100, 200), [[255, 255], [0, 0]])
