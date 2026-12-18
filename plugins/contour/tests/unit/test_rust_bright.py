import importlib

import numpy as np


def test_native_bright_kernel_preserves_disk_and_ring_weights():
    backend = importlib.import_module("contour._native.backend")
    kernel = backend.bright_kernel(4.0)
    assert kernel.shape == (9, 9)
    assert kernel.dtype == np.float32
    assert kernel[4, 4] == np.float32(1 / 13)
    assert kernel[4, 7] == -np.float32(1 / 24)
    assert kernel[0, 0] == 0.0


def test_native_distance_index_uses_strict_distance():
    backend = importlib.import_module("contour._native.backend")
    index = backend.BrightCenterDistanceIndex(5.0)
    index.add(0.0, 0.0)
    assert index.is_close(2.0, 2.0)
    assert not index.is_close(3.0, 4.0)


def test_native_bright_plateau_is_one_candidate():
    backend = importlib.import_module("contour._native.backend")
    response = np.zeros((8, 8), dtype=np.uint8)
    response[2:4, 4:6] = 200
    assert backend.bright_maxima(response, np.full_like(response, 255)) == [(4.5, 2.5, 200.0)]
