from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader, SequentialSampler, Subset

from neuralimage.lib.data_interfaces import SampleCutMode, SampleGenerationSettings, SamplePrepareSettings, TrainingParameters
from neuralimage.model.NeuralNetwork.dataset import NoCutDataset, PatchSampleRequest, SyntheticDefectDataset
from neuralimage.model.general_neural_handler_parts.composite_dataset import CompositeDataset
from neuralimage.model.general_neural_handler_parts.indexed_dataset import IndexedDataset
from neuralimage.model.general_neural_handler_parts.random_patch_batch_sampler import RandomPatchBatchSampler
from neuralimage.targets import dataset_hooks, prepared_maps
from neuralimage.targets.config import BASIC_TARGET_NAMES, GEOMETRY_TARGET_NAMES
from neuralimage.targets.dataset_hooks import maybe_build_supervision_target


def _dataset(root: Path, *, random_crop=False, synthetic=False, image_defects=False):
    path = root / 'mask.png'
    image = np.random.default_rng(3).integers(0, 256, (96, 96), dtype=np.uint8)
    image = (image > 180).astype(np.uint8) * 255
    Image.fromarray(image).save(path)
    settings = TrainingParameters(
        image_path=root, label_path=root, shuffle=False, validation=False, validation_percent=0,
        batch_size=2, cut_mode=SampleCutMode.online, colors=1, epochs=2,
        generation=SampleGenerationSettings(
            step=32, segment_size=(32, 32), vertical_rotation=False, horizontal_rotation=False,
            channels=1, shuffle_patches_in_frame=False, random_crop=random_crop, crops_per_image=4,
        ),
        prepare=SamplePrepareSettings(enable_crop=False, enable_resize=False),
    )
    if image_defects:
        from neuralimage.augmentations import PCBDefectAugmentor

        settings.generation.additional_augmentation = True
        settings.generation.augmentation_noise_probability = 1.0
        settings.generation.augmentation_noise_sigma = 0.5
        settings.pcb_defects = PCBDefectAugmentor({
            'enabled': True, 'defect_probability': 1.0, 'use_input_mask': False,
            'use_defect_mask_as_label': False, 'min_defects': 1, 'max_defects': 1,
        }).config
    config = settings.supervision_targets
    for name in BASIC_TARGET_NAMES:
        setattr(config.basic, name, True)
    for name in GEOMETRY_TARGET_NAMES:
        setattr(config.geometry, name, True)
    config.cache_size = 1
    if synthetic:
        settings.synthetic_defect_generator = {'enabled': True, 'image_size_xy': [64, 64]}
        return SyntheticDefectDataset(1, settings)
    return NoCutDataset([(path, path)], settings)


def _unexpected(*args, **kwargs):
    pytest.fail('training regenerated a prepared target')


def _full_targets(dataset, cutter):
    return maybe_build_supervision_target(cutter.label_matrix, dataset._supervision_targets)


def test_default_prepares_full_frames_only_before_first_batch(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path)
    train = DataLoader(dataset, batch_size=1)
    calls = []
    generate = prepared_maps.iter_supervision_maps

    def counted(mask, **kwargs):
        calls.append(mask.shape)
        return generate(mask, **kwargs)

    monkeypatch.setattr(prepared_maps, 'iter_supervision_maps', counted)
    monkeypatch.setattr(dataset, 'raw_mask', _unexpected)
    with prepared_maps.prepared_training_targets(train, None, None, lambda line: None, lambda: False):
        assert calls == [(96, 96)]
        for _ in range(2):
            dataset.set_epoch()
            with prepared_maps.prepared_epoch_targets(train, lambda line: None):
                for _, targets in train:
                    assert targets['skeleton'].shape == targets['mask'].shape
        assert calls == [(96, 96)]


def test_internal_patch_boundary_keeps_full_frame_distances(tmp_path):
    dataset = _dataset(tmp_path)
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[10:86, 10:86] = 255
    Image.fromarray(mask).save(tmp_path / 'mask.png')
    loader = DataLoader(dataset, batch_size=1)
    with prepared_maps.prepared_training_targets(loader, None, None, lambda line: None, lambda: False):
        cutter = dataset._get_frame_cutter(0, shuffle=False)
        index = next(i for i in range(len(dataset)) if cutter.resolve_part_coordinates(i) == (32, 32, 64, 64))
        _, target = dataset[index]
        expected = _full_targets(dataset, cutter)['sdf'][:, 32:64, 32:64]
        torch.testing.assert_close(target['sdf'], expected)
        patch_only = maybe_build_supervision_target(target['mask'], dataset._supervision_targets)
        assert not torch.equal(target['sdf'], patch_only['sdf'])
        assert target['sdf__valid'][0, 0, 0] == 1


def test_no_selected_targets_skips_disk_preparation(tmp_path, monkeypatch):
    from neuralimage.targets.config import SupervisionTargetsParameters

    dataset = _dataset(tmp_path)
    dataset._supervision_targets = SupervisionTargetsParameters()
    monkeypatch.setattr(prepared_maps, 'TemporaryDirectory', _unexpected)
    loader = DataLoader(dataset, batch_size=1)
    with prepared_maps.prepared_training_targets(loader, None, None, _unexpected, lambda: False):
        _, mask = next(iter(loader))
        assert torch.is_tensor(mask)


@pytest.mark.parametrize('workers', [0, 1])
def test_prepared_train_and_subset_match_all_full_frame_heads_across_epochs(tmp_path, workers):
    dataset = _dataset(tmp_path)
    train = DataLoader(dataset, batch_size=2, num_workers=workers)
    control = DataLoader(Subset(dataset, [0]), batch_size=1)
    cutter = dataset._get_frame_cutter(0, shuffle=False)
    full = _full_targets(dataset, cutter)
    with prepared_maps.prepared_training_targets(train, None, control, lambda line: None, lambda: False):
        directory = dataset._prepared_targets.directory
        for _ in range(2):
            dataset.set_epoch()
            with prepared_maps.prepared_epoch_targets(train, lambda line: None):
                count = 0
                for _, targets in train:
                    for row in range(len(targets['mask'])):
                        left, top, right, bottom = cutter.resolve_part_coordinates(count)
                        for name in full:
                            expected = full[name][:, top:bottom, left:right]
                            torch.testing.assert_close(targets[name][row], expected, atol=0, rtol=0)
                        count += 1
                assert count == len(dataset)
    assert not directory.exists()


@pytest.mark.parametrize('variable', [False, True])
def test_random_draws_match_slices_of_one_source_frame_in_worker(tmp_path, variable):
    dataset = _dataset(tmp_path, random_crop=True)
    sampler = RandomPatchBatchSampler(SequentialSampler(dataset), batch_size=2, min_size=(32, 32), max_size=(64, 64))
    train = DataLoader(dataset, batch_sampler=sampler, num_workers=1) if variable else DataLoader(dataset, batch_size=2, num_workers=1)
    with prepared_maps.prepared_training_targets(train, None, None, lambda line: None, lambda: False):
        for _ in range(2):
            dataset.set_epoch()
            cutter = dataset._get_frame_cutter(0, shuffle=dataset.shuffle_patches_in_frame)
            full = _full_targets(dataset, cutter)
            with prepared_maps.prepared_epoch_targets(train, lambda line: None):
                index = 0
                for _, targets in train:
                    for row, mask in enumerate(targets['mask']):
                        size = (mask.shape[-1], mask.shape[-2])
                        if variable:
                            _, _, bounds = cutter.get_sized_item(index, size_xy=size)
                        else:
                            bounds = cutter.resolve_part_coordinates(index)
                        x, y, right, bottom = bounds
                        for name, values in full.items():
                            torch.testing.assert_close(targets[name][row], values[:, y:bottom, x:right], atol=0, rtol=0)
                        index += 1


def test_raw_geometry_and_preparation_cancel_do_not_publish_partial_maps(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path)
    monkeypatch.setattr(dataset_hooks, 'generate_supervision_targets', _unexpected)
    assert IndexedDataset(dataset).geometry_score(0) >= 0
    loader = DataLoader(dataset, batch_size=1)
    progress = []
    with prepared_maps.prepared_training_targets(loader, None, None, progress.append, lambda: bool(progress)):
        assert not getattr(dataset, '_prepared_targets', None)
    assert len(progress) == 1


def test_variable_sizes_route_to_synthetic_and_real_leaves(tmp_path):
    real = _dataset(tmp_path, random_crop=True)
    synthetic = _dataset(tmp_path, synthetic=True)
    dataset = IndexedDataset(CompositeDataset(real, synthetic))
    sampler = RandomPatchBatchSampler(SequentialSampler(dataset), batch_size=2, min_size=(32, 32), max_size=(64, 64))
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=1)
    with prepared_maps.prepared_training_targets(loader, None, None, lambda line: None, lambda: False):
        dataset.set_epoch()
        with prepared_maps.prepared_epoch_targets(loader, lambda line: None):
            for _, targets, indices in loader:
                for row, index in enumerate(indices.tolist()):
                    leaf, local_index, _ = dataset._base_dataset._resolve_dataset_index(index)
                    cutter = leaf._get_frame_cutter(0, shuffle=leaf.shuffle_patches_in_frame)
                    full = _full_targets(leaf, cutter)
                    height, width = targets['mask'].shape[-2:]
                    _, _, (x, y, right, bottom) = cutter.get_sized_item(local_index, size_xy=(width, height))
                    for name in full:
                        torch.testing.assert_close(targets[name][row], full[name][:, y:bottom, x:right], atol=0, rtol=0)


def test_composite_offsets_follow_frame_lengths_after_epoch_change(tmp_path):
    real = _dataset(tmp_path)
    synthetic = _dataset(tmp_path, synthetic=True)
    dataset = CompositeDataset(real, synthetic)
    original = real.set_epoch
    def shrink():
        original()
        real._samples_amount -= 1
    real.set_epoch = shrink
    dataset.set_epoch()
    index = len(real)
    assert dataset._resolve_dataset_index(index)[:2] == (synthetic, 0)
    req = PatchSampleRequest(index, (64, 32))
    assert torch.equal(dataset[req][1]['mask'], synthetic[PatchSampleRequest(0, req.size_xy)][1]['mask'])


def test_image_derived_defect_masks_match_seeded_photometric_draw_in_worker(tmp_path):
    dataset = _dataset(tmp_path, image_defects=True)
    loader = DataLoader(dataset, batch_size=2, num_workers=1)
    with prepared_maps.prepared_training_targets(loader, None, None, lambda line: None, lambda: False):
        dataset.set_epoch()
        with prepared_maps.prepared_epoch_targets(loader, lambda line: None):
            cutter = dataset._get_frame_cutter(0, shuffle=dataset.shuffle_patches_in_frame)
            full = _full_targets(dataset, cutter)
            index = 0
            for _, targets in loader:
                for row in range(len(targets['mask'])):
                    x, y, right, bottom = cutter.resolve_part_coordinates(index)
                    for name in full:
                        torch.testing.assert_close(targets[name][row], full[name][:, y:bottom, x:right], atol=0, rtol=0)
                    index += 1
