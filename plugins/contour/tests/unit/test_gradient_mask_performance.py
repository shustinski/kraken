"""Exact contracts for the gradient-mask fast paths."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from contour._native import backend
from contour.vision.metal_recovery.gradient_watershed import (
    GradientWatershedConfig,
    build_conductor_seeds,
    gradient_watershed_mask,
    gradient_watershed_mask_from_seeds,
    selective_conductor_recovery,
)

pytestmark = pytest.mark.fast


def _frame(shape=(211, 267)):
    im = np.full(shape, 50, np.uint8)
    cv2.rectangle(im, (24, 26), (169, 135), 108, -1)
    cv2.rectangle(im, (24, 26), (169, 135), 138, 5)
    cv2.rectangle(im, (74, 48), (104, 107), 50, -1)
    return im


def test_shared_background_and_independent_sigma(monkeypatch):
    image = _frame()
    config = GradientWatershedConfig()
    calls = []
    original = cv2.GaussianBlur

    def blur(source, size, sigma, *args, **kwargs):
        if source.dtype == np.uint8 and sigma >= 10:
            calls.append(sigma)
        return original(source, size, sigma, *args, **kwargs)

    monkeypatch.setattr(cv2, "GaussianBlur", blur)
    expected = build_conductor_seeds(image, config)
    assert expected is not None and expected.has_both_classes
    assert calls == [12]
    for sigma in (12.0, 13.0):
        settings = replace(config, boundary_background_sigma=sigma)
        expected_mask = selective_conductor_recovery(
            gradient_watershed_mask_from_seeds(image, expected), expected, settings
        )
        calls.clear()
        np.testing.assert_array_equal(gradient_watershed_mask(image, settings), expected_mask)
        assert calls == ([12.0] if sigma == 12.0 else [12.0, 13.0])


def test_square_axis_kernel_runs_once(monkeypatch):
    calls = []
    op = cv2.morphologyEx

    def track(*args):
        calls.append(args[2].shape)
        return op(*args)

    monkeypatch.setattr(cv2, "morphologyEx", track)
    image = _frame()
    actual = backend.axis_lines(image, 3)
    np.testing.assert_array_equal(actual, op(image, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    assert calls == [(3, 3)]


def test_watershed_marker_precedence_and_strides(monkeypatch):
    source = _frame()[::2, ::2]
    core = np.asfortranarray((source > 80).astype(np.uint8))
    groove = (source > 80).astype(np.uint8)[:, ::-1]
    assert np.any((core > 0) & (groove > 0))
    expected = np.zeros(source.shape, np.int32)
    expected[core > 0] = 2
    expected[groove > 0] = 1
    assert set(np.unique(expected)) == {0, 1, 2}

    def capture(image, markers):
        np.testing.assert_array_equal(markers, expected)
        np.testing.assert_array_equal(image[:, :, 2], source)
        assert markers.dtype == np.int32

    monkeypatch.setattr(cv2, "watershed", capture)
    np.testing.assert_array_equal(backend.watershed_from_seeds(source, core, groove), np.where(expected == 2, 255, 0))


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("refine", [False, True])
def test_gradient_matches_separate_stages_and_owns_output(check, refine):
    image = _frame()[::-1, ::-1]
    original = image.copy()
    config = GradientWatershedConfig(rim_probe_px=3, seed_speckle_px=0, boundary_relief=9.75, core_margin=12.25)
    seeds = build_conductor_seeds(image, config, check_presence=check)
    assert seeds is not None and seeds.has_both_classes
    baseline = gradient_watershed_mask_from_seeds(image, seeds)
    expected = selective_conductor_recovery(baseline, seeds, config) if refine else baseline
    result = gradient_watershed_mask(image, config, check_presence=check, refine=refine)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)
    assert not np.shares_memory(image, result)


def test_large_worker_overlaps_independent_stages_and_joins_on_error(monkeypatch):
    import os
    import threading

    if (os.process_cpu_count() or 1) < 4:
        pytest.skip("needs spare CPU capacity")
    monkeypatch.delenv("KRAKEN_COMPUTE_WORKERS", raising=False)
    original_threads = cv2.getNumThreads()
    image = np.tile(_frame(), (5, 4))
    config = GradientWatershedConfig()
    cv2.setNumThreads(1)
    try:
        main = threading.get_ident()
        observed = []
        blur = cv2.GaussianBlur
        original_watershed = cv2.watershed

        def track_blur(*args, **kwargs):
            if args[0].dtype == np.float32:
                observed.append(threading.get_ident())
            return blur(*args, **kwargs)

        def fail(*args):
            observed.append(threading.get_ident())
            raise RuntimeError("watershed failed")

        monkeypatch.setattr(cv2, "GaussianBlur", track_blur)
        monkeypatch.setattr(cv2, "watershed", fail)
        with pytest.raises(RuntimeError, match="watershed failed"):
            gradient_watershed_mask(image, config, check_presence=False)
        assert observed and main not in observed
        monkeypatch.setattr(cv2, "watershed", original_watershed)
        actual = gradient_watershed_mask(image, config, check_presence=False)
        observed.clear()
        monkeypatch.setenv("KRAKEN_COMPUTE_WORKERS", "1")
        expected = gradient_watershed_mask(image, config, check_presence=False)
        assert set(observed) == {main}
        np.testing.assert_array_equal(actual, expected)
    finally:
        cv2.setNumThreads(original_threads)


def test_radius_pass_skipped_when_no_component_touches_the_border(monkeypatch):
    mask = np.zeros((67, 70), np.uint8)
    mask[12:23, 12:25] = 255
    image = mask.copy()
    image[:] = 150

    def unexpected(*args):
        pytest.fail("interior components never use the distance fallback")

    monkeypatch.setattr(cv2, "distanceTransform", unexpected)
    np.testing.assert_array_equal(backend.rim_seeds(mask, image, 120.0, 2), mask)
    assert not backend.rim_seeds(mask, image, 180.0, 2).any()


def test_core_contrast_no_full_frame_float_accumulator(monkeypatch):
    image = _frame()
    config = GradientWatershedConfig()
    expected = backend.core_seeds(image, 51.0, 67.0, 108.0, config)
    original = np.zeros_like

    def check(a, *args, **kwargs):
        if a.dtype == np.float32 and a.shape == image.shape:
            pytest.fail("the three scales can accumulate into the byte mask")
        return original(a, *args, **kwargs)

    monkeypatch.setattr(np, "zeros_like", check)
    np.testing.assert_array_equal(backend.core_seeds(image, 51.0, 67.0, 108.0, config), expected)


def test_marker_dimension_error_is_reported_before_watershed():
    a = np.zeros((3, 4), np.uint8)
    with pytest.raises(ValueError, match="dimensions"):
        backend.watershed_from_seeds(a, a[:1], a)
