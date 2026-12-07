from __future__ import annotations

import random
import tracemalloc

import numpy as np
import pytest
from PIL import Image

from neuralimage.lib.data_interfaces import SampleGenerationSettings
from neuralimage.lib.images import SampleFastCutter


def _cutter(shape=(13, 17), **kwargs):
    label = (np.indices(shape).sum(axis=0) % 3 == 0).astype(np.float32)
    params = SampleGenerationSettings(
        step=5,
        segment_size=(8, 8),
        channels=1,
        vertical_rotation=True,
        horizontal_rotation=True,
        flip_x=True,
        flip_y=True,
        **kwargs,
    )
    return SampleFastCutter((label[None], label[None]), params)


@pytest.mark.parametrize("shape", [(13, 17), (5, 7)])
@pytest.mark.parametrize("random_scale", [False, True])
@pytest.mark.parametrize("size_xy", [None, (6, 9), (21, 19)])
def test_binary_maps_match_actual_label_geometry(shape, random_scale, size_xy):
    random.seed(129)
    cutter = _cutter(shape, random_crop=random_scale, scale_augmentation=random_scale)
    source = cutter.label_matrix[0]
    for item in range(len(cutter)):
        expected = (cutter[item][1] if size_xy is None else cutter.get_sized_item(item, size_xy=size_xy)[1])[0]
        for name in ("boundary", "tangent__valid"):
            actual = cutter.crop_target_map(name, source, item, size_xy=size_xy)
            np.testing.assert_array_equal(actual, expected)


def test_float_resize_preserves_signed_precision_and_channel_axis():
    cutter = _cutter((5, 7))
    source = np.linspace(-0.8723, 0.9731, 35, dtype=np.float32).reshape(5, 7)
    expected = np.asarray(Image.fromarray(source).resize((8, 8), Image.Resampling.BILINEAR))
    actual = cutter.crop_target_map("sdf", source, 0)
    np.testing.assert_array_equal(actual, expected)
    result = cutter.crop_target_map("corner", source[..., None], 0)
    np.testing.assert_array_equal(result[..., 0], expected)
    assert result.shape == (8, 8, 1)


@pytest.mark.parametrize("name", ["orientation", "tangent"])
@pytest.mark.parametrize("size_xy", [None, (6, 9)])
def test_axial_rotation_and_flip_signs(name, size_xy):
    cutter = _cutter()
    source = np.broadcast_to(np.array([0.6, 0.8], np.float32), (13, 17, 2)).copy()
    for item, variant in enumerate(cutter._transform_variants):
        expected = np.array([0.6, 0.8], np.float32)
        if variant in {"rotate_90", "rotate_270"}:
            expected *= -1
        elif variant in {"flip_x", "flip_y"}:
            expected[1] *= -1
        actual = cutter.crop_target_map(name, source, item, size_xy=size_xy)
        np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=1e-6)


def test_axial_anisotropic_resize_preserves_magnitude_and_zero_vectors():
    cutter = _cutter((4, 8))
    source = np.zeros((4, 8, 2), dtype=np.float32)
    source[:, :4, 1] = 0.5  # 45 degrees, magnitude 0.5
    actual = cutter.crop_target_map("orientation", source, 0)
    # Resizing 8x4 to 8x8 doubles dy: cos(2*atan(2))=-3/5, sin=4/5.
    np.testing.assert_allclose(actual[:, :4], np.broadcast_to([-0.3, 0.4], (8, 4, 2)), atol=1e-6)
    np.testing.assert_array_equal(actual[:, 4:], 0)


def test_axial_window_resize_applies_rotation_before_anisotropic_scale():
    cutter = _cutter((4, 8))
    source = np.broadcast_to(np.array([0.0, 0.5], np.float32), (4, 8, 2))
    item = cutter._transform_variants.index("rotate_90")
    actual = cutter.crop_target_map("tangent", source, item, size_xy=(6, 10))
    # Rotation maps the 45-degree tangent to -45 degrees. The rotated 4x8
    # source grows to 6x10: transformed direction is (1.5, -1.25).
    dx, dy = 1.5, -1.25
    expected = 0.5 * np.array([dx * dx - dy * dy, 2 * dx * dy]) / (dx * dx + dy * dy)
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=1e-6)


def test_readonly_mmap_window_uses_only_patch_memory(tmp_path):
    shape = (2048, 2048)
    cutter = _cutter(shape)
    path = tmp_path / "maps.npy"
    np.save(path, np.zeros((*shape, 2), dtype=np.float32))
    source = np.load(path, mmap_mode="r")
    # A rotated, rectangular physical window must not materialize the full frame.
    item = cutter._transform_variants.index("rotate_90")
    tracemalloc.start()
    try:
        actual = cutter.crop_target_map("orientation", source, item, size_xy=(6, 9))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert actual.shape == (9, 6, 2)
    assert actual.flags.c_contiguous and actual.flags.writeable
    assert peak < source.nbytes // 8
    np.testing.assert_array_equal(source[0, 0], 0)


@pytest.mark.parametrize("source", [np.zeros((3,)), np.zeros((2, 3)), np.zeros((13, 17, 0))])
def test_invalid_source_shape_is_rejected(source):
    with pytest.raises(ValueError, match="target map"):
        _cutter().crop_target_map("boundary", source, 0)


def test_invalid_window_size_is_rejected():
    cutter = _cutter()
    with pytest.raises(ValueError, match="positive"):
        cutter.crop_target_map("boundary", cutter.label_matrix[0], 0, size_xy=(0, 8))


def test_invalid_axial_channel_count_is_rejected():
    cutter = _cutter()
    with pytest.raises(ValueError, match="two channels"):
        cutter.crop_target_map("orientation", cutter.label_matrix[0], 0)
