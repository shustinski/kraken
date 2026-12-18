import importlib

import numpy as np


def test_native_band_peak_threshold_and_plateau_order():
    backend = importlib.import_module("contour._native.backend")
    score = np.array([0.0, 1.0, 1.0, 0.0, 0.1], np.float32)
    assert backend.bands_score_peaks(score) == [1, 2]


def test_native_boundary_bilinear_keeps_float32_arithmetic():
    backend = importlib.import_module("contour._native.backend")
    values = np.array([[0.0, 2.0], [4.0, 6.0]], np.float32)
    assert backend.boundary_sample(values, 0.5, 0.5) == 3.0


def test_native_planar_regions_uses_four_connectivity():
    backend = importlib.import_module("contour._native.backend")
    barrier = np.array([[0, 255], [255, 0]], np.uint8)
    labels, count = backend.boundary_planar(barrier)
    assert count == 2
    assert labels.tolist() == [[1, 0], [0, 2]]


def test_boundary_region_percentiles_keep_float64_input_precision():
    backend = importlib.import_module("contour._native.backend")
    intensity = np.array([[1 + 2**-30, 1 + 3 * 2**-30]], dtype=np.float64)
    result = backend.boundary_percentiles(np.ones((1, 2), np.int32), intensity, np.array([1]))
    assert result[1][1] == 1 + 2 * 2**-30
