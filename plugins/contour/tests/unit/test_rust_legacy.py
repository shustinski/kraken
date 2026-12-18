import importlib

import numpy as np


def test_legacy_peak_native_preserves_coordinate_order():
    backend = importlib.import_module("contour._native.backend")
    response = np.array([[0, 0], [0, 200]], dtype=np.uint8)
    assert backend.legacy_peaks(response, 1) == [(1, 1)]


def test_legacy_peak_native_reads_strided_numpy_coordinate_views():
    backend = importlib.import_module("contour._native.backend")
    response = np.zeros((8, 8), dtype=np.uint8)
    response[1, 1] = 200
    response[6, 6] = 220
    assert backend.legacy_peaks(response, 1) == [(6, 6), (1, 1)]


def test_legacy_isolation_native_preserves_missing_and_oversized_cases():
    backend = importlib.import_module("contour._native.backend")
    assert backend.legacy_isolation_score(None, 2) == 1.0
    assert backend.legacy_isolation_score((100, 100, 2), 2) == 0.0


def test_legacy_refine_native_keeps_flat_patch_center():
    backend = importlib.import_module("contour._native.backend")
    assert backend.legacy_refine(np.full((8, 8), 80, np.uint8), 2, 2, 3, True) == (2.0, 2.0)


def test_legacy_empty_context_keeps_shared_sentinel():
    from contour.application.use_cases.processing import _core

    backend = importlib.import_module("contour._native.backend")
    mask = np.zeros((4, 4), dtype=np.uint8)
    assert backend.legacy_context(mask, mask, True) is _core._EMPTY_ISOLATION


def test_legacy_saved_templates_skip_invalid_payloads():
    from types import SimpleNamespace

    backend = importlib.import_module("contour._native.backend")
    settings = SimpleNamespace(via_template_images=[[[0, 255], [255, 0]], [1, 2], [], object()])
    templates = backend.legacy_templates(settings)
    assert len(templates) == 1
    assert templates[0].dtype == np.uint8
    assert templates[0].tolist() == [[0, 255], [255, 0]]


def test_legacy_flat_template_preserves_intensity():
    backend = importlib.import_module("contour._native.backend")
    template = np.full((3, 3), 80, dtype=np.uint8)
    assert np.array_equal(backend.legacy_normalize(template), template)
