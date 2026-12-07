from __future__ import annotations

import pickle
import random

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from neuralimage.lib.data_interfaces import SampleCutMode, SampleGenerationSettings, SamplePrepareSettings, TrainingParameters
from neuralimage.model.NeuralNetwork.dataset import NoCutDataset, SyntheticDefectDataset
from neuralimage.targets import dataset_hooks, prepared_maps


def _dataset(tmp_path, *, synthetic=False):
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:56, 8:56] = 255
    path = tmp_path / 'frame.png'
    Image.fromarray(mask).save(path)
    settings = TrainingParameters(
        image_path=tmp_path, label_path=tmp_path, colors=1, shuffle=False,
        validation=False, validation_percent=0, batch_size=1, cut_mode=SampleCutMode.online, epochs=2,
        generation=SampleGenerationSettings(
            segment_size=(32, 32), step=32, channels=1,
            horizontal_rotation=False, vertical_rotation=False,
            shuffle_patches_in_frame=False,
        ),
        prepare=SamplePrepareSettings(enable_resize=False, enable_crop=False),
    )
    settings.supervision_targets.basic.sdf = True
    if synthetic:
        settings.synthetic_defect_generator = {'enabled': True, 'image_size_xy': [64, 64]}
        return SyntheticDefectDataset(1, settings)
    return NoCutDataset([(path, path)], settings)


@pytest.mark.parametrize('synthetic', [False, True])
def test_frame_source_iteration_avoids_cutter_plans_and_preserves_rng(tmp_path, monkeypatch, synthetic):
    dataset = _dataset(tmp_path, synthetic=synthetic)
    cutter = dataset._get_frame_cutter(0, shuffle=False)

    def unexpected(*args, **kwargs):
        pytest.fail('frame preparation enumerated a patch plan')

    monkeypatch.setattr(dataset, '_build_frame_cutter', unexpected)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    frames = list(dataset._supervision_frame_sources())
    assert len(frames) == 1
    np.testing.assert_array_equal(frames[0][1], cutter.label_matrix[0])
    assert python_state == random.getstate()
    actual = np.random.get_state()
    assert numpy_state[0] == actual[0] and numpy_state[2:] == actual[2:]
    np.testing.assert_array_equal(numpy_state[1], actual[1])


@pytest.mark.parametrize('synthetic', [False, True])
def test_direct_dataset_generates_full_frame_once_and_retains_primary_label(tmp_path, monkeypatch, synthetic):
    dataset = _dataset(tmp_path, synthetic=synthetic)
    shapes = []
    original = dataset_hooks.generate_supervision_targets

    def generate(mask, **kwargs):
        shapes.append(mask.shape)
        return original(mask, **kwargs)

    monkeypatch.setattr(dataset_hooks, 'generate_supervision_targets', generate)
    for index in range(len(dataset)):
        expected = dataset.raw_mask(index)
        _, target = dataset[index]
        np.testing.assert_array_equal(target['mask'].numpy(), np.asarray(expected))
    assert shapes == [(64, 64)]


def test_pcb_auxiliary_training_applies_defects_to_frame_once(tmp_path):
    dataset = _dataset(tmp_path)
    shapes = []

    def defects(image, label, **kwargs):
        shapes.append(label.shape)
        changed = np.zeros_like(label)
        changed[:, 4:48, 4:48] = 1
        return changed.copy(), changed.copy(), changed.copy()

    dataset._defect_augmentor = defects
    for index in range(len(dataset)):
        image, target = dataset[index]
        np.testing.assert_array_equal(image, target['mask'].numpy())
    assert shapes == [(1, 64, 64)]
    assert dataset._supervision_epoch_dependent()


def test_prepared_frame_revisit_and_pickle_have_owned_patch_storage(tmp_path):
    dataset = _dataset(tmp_path)
    second = tmp_path / 'second.png'
    Image.fromarray(np.tri(64, dtype=np.uint8) * 255).save(second)
    dataset.samples.append((second, second))
    dataset._calculate_len()
    loader = DataLoader(dataset, batch_size=1)
    with prepared_maps.prepared_training_targets(loader, None, None, lambda line: None, lambda: False):
        _, first = dataset[0]
        saved = first['sdf'].clone()
        dataset[dataset._frame_lengths[0]]
        _, revisit = dataset[0]
        torch.testing.assert_close(first['sdf'], saved, atol=0, rtol=0)
        torch.testing.assert_close(revisit['sdf'], saved, atol=0, rtol=0)
        restored = pickle.loads(pickle.dumps(dataset))
        _, copied = restored[0]
        torch.testing.assert_close(copied['sdf'], saved, atol=0, rtol=0)
        restored._prepared_targets.close()


def test_direct_frame_cache_respects_mutated_config(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path)
    calls = []
    generate = dataset_hooks.generate_supervision_targets

    def counted(mask, **kwargs):
        calls.append(kwargs['basic_config'].sdf_clip)
        return generate(mask, **kwargs)

    monkeypatch.setattr(dataset_hooks, 'generate_supervision_targets', counted)
    dataset[0]
    dataset._supervision_targets.basic.sdf_clip = 5.0
    dataset[0]
    assert len(calls) == 2 and calls[-1] == 5.0
