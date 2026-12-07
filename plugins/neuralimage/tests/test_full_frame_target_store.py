from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from torch.utils.data import Subset

from neuralimage.targets.config import SupervisionTargetConfig, SupervisionTargetsParameters
from neuralimage.targets import prepared_maps
from neuralimage.targets.registry import generate_supervision_targets


class FrameSource:
    def __init__(self, *, dynamic=False):
        self._supervision_targets = SupervisionTargetsParameters(
            basic=SupervisionTargetConfig(boundary=True),
        )
        self.dynamic = dynamic
        self.epoch = 0
        self.visits = 0

    def __len__(self):
        raise AssertionError("Preparation must not inspect the patch count")

    def _supervision_epoch_dependent(self):
        return self.dynamic

    def _supervision_frame_sources(self):
        for index in range(2):
            self.visits += 1
            mask = np.zeros((24, 32), dtype=np.float32)
            mask[4:18, 8 + index : 20] = 1
            yield f"{self.epoch}/{index}", mask


def test_preparation_visits_frames_not_subset_patches_and_uses_memmap(monkeypatch):
    source = FrameSource()
    loader = SimpleNamespace(dataset=Subset(source, range(1_000_000)))
    calls = []
    generate = prepared_maps.iter_supervision_maps

    def recording(mask, **kwargs):
        calls.append(mask.shape)
        return generate(mask, **kwargs)

    monkeypatch.setattr(prepared_maps, "iter_supervision_maps", recording)
    with prepared_maps.prepared_training_targets(loader, loader, None, lambda _: None, lambda: False):
        store = source._prepared_targets
        directory = store.directory
        assert source.visits == 2
        assert calls == [(24, 32), (24, 32)]
        maps = store.load_frame("0/0")
        assert isinstance(maps["boundary"], np.memmap)
        assert not maps["boundary"].flags.writeable
        expected = generate_supervision_targets(
            next(FrameSource()._supervision_frame_sources())[1], basic_config=source._supervision_targets.basic
        )
        np.testing.assert_array_equal(maps["boundary"], expected["boundary"])
        restored = pickle.loads(pickle.dumps(store))
        assert len(pickle.dumps(store)) < 10_000
        np.testing.assert_array_equal(restored.load_frame("0/0")["boundary"], expected["boundary"])
        restored.close()
    assert not directory.exists()
    assert source._prepared_targets is None


def test_dynamic_frames_are_rebuilt_once_per_epoch_and_cleaned():
    source = FrameSource(dynamic=True)
    loader = SimpleNamespace(dataset=source)
    with prepared_maps.prepared_training_targets(loader, None, None, lambda _: None, lambda: False):
        for epoch in (1, 2):
            source.epoch = epoch
            with prepared_maps.prepared_epoch_targets(loader, lambda _: None):
                store = source._prepared_targets
                directory = store.directory
                assert store.load_frame(f"{epoch}/0")["boundary"].shape == (24, 32)
            assert not directory.exists()
        assert source.visits == 4


def test_failed_preparation_leaves_no_attached_store(monkeypatch):
    source = FrameSource()
    loader = SimpleNamespace(dataset=source)

    def fail(*args, **kwargs):
        raise RuntimeError("generator failure")

    monkeypatch.setattr(prepared_maps, "iter_supervision_maps", fail)
    with pytest.raises(RuntimeError, match="generator failure"):
        with prepared_maps.prepared_training_targets(loader, None, None, lambda _: None, lambda: False):
            pytest.fail("must not start training")
    assert source._prepared_targets is None


def test_failed_training_shuts_workers_before_epoch_maps_are_deleted(monkeypatch):
    from contextlib import contextmanager
    from neuralimage.model.NeuralNetwork.model_train_and_recognition_parts.run_train_epoch import RunTrainEpochMixin

    events = []

    class WorkerIterator:
        def _shutdown_workers(self):
            events.append('workers stopped')

    class Loader:
        persistent_workers = False

        def __iter__(self):
            return iter(())

    class Harness(RunTrainEpochMixin):
        _train_dataloader = Loader()
        _bus = SimpleNamespace(put=lambda _: None)

        def _setup_epoch_sampler(self):
            return None

        def _run_prepared_train_epoch(self, *args, **kwargs):
            raise RuntimeError('training failed')

    @contextmanager
    def target_context(*args):
        try:
            yield
        finally:
            events.append('maps removed')

    iterator = WorkerIterator()
    monkeypatch.setattr(Loader, '__iter__', lambda self: iterator)
    monkeypatch.setattr(WorkerIterator, '__next__', lambda self: None, raising=False)
    monkeypatch.setattr(prepared_maps, 'prepared_epoch_targets', target_context)
    with pytest.raises(RuntimeError, match='training failed'):
        Harness()._run_train_epoch(0, None, None)
    assert events == ['workers stopped', 'maps removed']


def test_run_cleanup_stops_persistent_inline_loader_workers():
    source = FrameSource()
    events = []
    loader = SimpleNamespace(dataset=source, _iterator=None)
    with prepared_maps.prepared_training_targets(None, loader, None, lambda _: None, lambda: False):
        directory = source._prepared_targets.directory

        def shutdown():
            assert directory.exists()
            events.append('stopped')

        loader._iterator = SimpleNamespace(_shutdown_workers=shutdown)
    assert events == ['stopped']
    assert loader._iterator is None
    assert not directory.exists()
