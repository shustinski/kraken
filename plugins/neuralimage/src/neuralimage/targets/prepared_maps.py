"""Run-local, lossless full-frame maps shared by loader workers through mmap."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import numpy as np
from torch.utils.data import Subset

from neuralimage.targets.registry import _target_cache_key, iter_supervision_maps


class PreparedTargetStore:
    """Small picklable frame index; full map pixels stay in read-only mapped files.

    Returned arrays are borrowed until the next ``load_frame`` or ``close`` call.
    Callers must copy their cropped windows before retaining them as tensors.
    """

    def __init__(self, directory: Path, frames: dict[Hashable, dict[str, Path]] | None = None):
        self.directory = directory
        self.frames = frames if frames is not None else {}
        self._frame_key: Hashable | None = None
        self._bundle: dict[str, np.ndarray] = {}

    def __getstate__(self):
        # numpy.memmap's default pickle serializes pixels, not its file mapping.
        return {"directory": self.directory, "frames": self.frames}

    def __setstate__(self, state):
        self.directory = state["directory"]
        self.frames = state["frames"]
        self._frame_key = None
        self._bundle = {}

    def load_frame(self, frame_key: Hashable) -> dict[str, np.ndarray]:
        if frame_key != self._frame_key or not self._bundle:
            self.close()
            bundle = {}
            try:
                for name, path in self.frames[frame_key].items():
                    bundle[name] = np.load(path, mmap_mode="r", allow_pickle=False)
            except BaseException:
                self._close_bundle(bundle)
                raise
            self._frame_key = frame_key
            self._bundle = bundle
        return self._bundle

    @staticmethod
    def _close_bundle(bundle: dict[str, np.ndarray]) -> None:
        for array in bundle.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                mapping.close()

    def close(self) -> None:
        self._close_bundle(self._bundle)
        self._bundle = {}
        self._frame_key = None


def _leaf_datasets(dataset):
    """Visit source datasets, never enumerate a patch sampler or subset indices."""
    if dataset is None:
        return
    if isinstance(dataset, Subset):
        yield from _leaf_datasets(dataset.dataset)
    elif hasattr(dataset, "_base_dataset"):
        yield from _leaf_datasets(dataset._base_dataset)
    elif hasattr(dataset, "_datasets"):
        for child in dataset._datasets:
            yield from _leaf_datasets(child)
    elif hasattr(dataset, "_supervision_frame_sources"):
        config = dataset._supervision_targets
        if config is not None and config.any_enabled():
            yield dataset


def _prepare_dataset(dataset, directory: Path, log: Callable[[str], None], cancelled: Callable[[], bool]) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    config = dataset._supervision_targets
    frames: dict[Hashable, dict[str, Path]] = {}
    started = last_report = time.monotonic()
    log("Подготовка карт предсказаний по полным кадрам: 0")
    generated = 0
    sources = dataset._supervision_frame_sources()
    try:
        for frame_key, mask in sources:
            if cancelled():
                return False
            # Hash once per original frame during preparation, never per window.
            key = _target_cache_key(mask, config.basic, config.geometry, config.enabled_targets())
            names = tuple(name for target in config.enabled_targets() for name in (target, f"{target}__valid"))
            paths = {name: directory / f"{key}-{name}.npy" for name in names}
            if not all(path.is_file() for path in paths.values()):
                for name, array in iter_supervision_maps(
                    mask, basic=config.basic, geometry=config.geometry, enabled_targets=config.enabled_targets(),
                ):
                    if cancelled():
                        return False
                    np.save(paths[name], array, allow_pickle=False)
                generated += 1
            frames[frame_key] = paths
            if time.monotonic() - last_report >= 2:
                log(f"Подготовка карт предсказаний по полным кадрам: {len(frames)}")
                last_report = time.monotonic()
    finally:
        # Close generator contexts even on cancellation, restoring source/RNG state.
        close = getattr(sources, "close", None)
        if close is not None:
            close()
    dataset._prepared_targets = PreparedTargetStore(directory, frames)
    log(
        f"Карты предсказаний готовы: {len(frames)} полных кадров, {generated} новых наборов, "
        f"{time.monotonic() - started:.2f} с."
    )
    return True


@contextmanager
def prepared_training_targets(
    train, validation, control, log: Callable[[str], None], cancelled: Callable[[], bool]
) -> Iterator[None]:
    """Prepare immutable frames before starting training; parent owns all files."""
    leaves = []
    seen = set()
    for loader in (train, validation, control):
        for dataset in _leaf_datasets(getattr(loader, "dataset", None)):
            if id(dataset) not in seen:
                seen.add(id(dataset))
                leaves.append((loader is train, dataset))
    if not leaves:
        yield
        return
    with TemporaryDirectory(prefix="neuralimage-targets-") as name:
        root = Path(name)
        attached = []
        try:
            for is_train, dataset in leaves:
                attached.append(dataset)
                dataset._prepared_targets = None
                dataset._epoch_target_root = None
                if cancelled():
                    break
                if is_train and dataset._supervision_epoch_dependent():
                    dataset._epoch_target_root = root
                elif not _prepare_dataset(dataset, root / "frames", log, cancelled):
                    break
            yield
        finally:
            # Inline/debugger training can leave persistent validation workers in
            # this process. They must release mappings before deleting the root.
            for loader in (train, validation, control):
                iterator = getattr(loader, "_iterator", None)
                shutdown = getattr(iterator, "_shutdown_workers", None)
                if shutdown is not None:
                    shutdown()
                    loader._iterator = None
            for dataset in attached:
                store = getattr(dataset, "_prepared_targets", None)
                if store is not None:
                    store.close()
                dataset._prepared_targets = None
                dataset._epoch_target_root = None


@contextmanager
def prepared_epoch_targets(loader, log: Callable[[str], None]) -> Iterator[None]:
    """Prepare changed source frames after set_epoch and before workers spawn.

    Crop size, rotation, random windows and distributed sampling do not affect
    this pass: all of them consume windows from the same frame maps.
    """
    with ExitStack() as stack:
        seen = set()
        for leaf in _leaf_datasets(loader.dataset):
            root = getattr(leaf, "_epoch_target_root", None)
            if root is None or id(leaf) in seen:
                continue
            seen.add(id(leaf))
            directory = Path(stack.enter_context(TemporaryDirectory(prefix="epoch-frames-", dir=root)))
            previous = getattr(leaf, "_prepared_targets", None)
            stack.callback(setattr, leaf, "_prepared_targets", previous)
            _prepare_dataset(leaf, directory, log, lambda: False)
            stack.callback(leaf._prepared_targets.close)
        yield
