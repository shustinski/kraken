"""dataset: getitem."""
from __future__ import annotations
from contextlib import contextmanager
import random

import numpy as np
from neuralimage.targets.dataset_hooks import (
    build_frame_supervision_target,
)

from neuralimage.model.NeuralNetwork.dataset_parts.extract_binary_single_channel import PatchSampleRequest

from neuralimage.model.NeuralNetwork.dataset_parts.index_in_list import index_in_list


@contextmanager
def _seeded_patch(seed: int):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class GetitemMixin:
    def raw_mask(self, index):
        return self._read_patch(index, mask_only=True)

    def __getitem__(self, index):
        return self._read_patch(index, mask_only=False)

    def _read_patch(self, index, *, mask_only: bool):
        requested_size: tuple[int, int] | None = None
        if isinstance(index, PatchSampleRequest):
            requested_size = tuple(int(value) for value in index.size_xy)
            index = int(index.index)
        if index < 0 or index >= self._samples_amount:
            raise IndexError('dataset index out of range')
        frame, part = index_in_list(index, self._lookup_len_list)
        if self._current_frame_index != frame:
            self._current_frame_index = frame
            self._current_image_cutter = self._get_frame_cutter(
                frame,
                shuffle=self.shuffle_patches_in_frame,
            )
        if requested_size is None:
            image, label = self._current_image_cutter[part]
            requested_coords = None
        else:
            image, label, requested_coords = self._current_image_cutter.get_sized_item(
                part,
                size_xy=requested_size,
            )
        augmented_local_image = None
        if not self._full_frame_pcb_supervision():
            image, label, augmented_local_image = self._apply_pcb_defects(
                image, label, frame=frame, part=part,
            )
        if mask_only:
            return label
        label = build_frame_supervision_target(
            label, self._supervision_targets, self._current_image_cutter, part,
            frame_key=self._supervision_frame_key(frame),
            prepared=getattr(self, '_prepared_targets', None), size_xy=requested_size,
        )
        if not self._use_context_branch:
            return image, label
        patch_metadata = self._build_patch_metadata(
            self._current_image_cutter,
            part,
            coords_px=requested_coords,
        )
        if self._use_cross_attention:
            global_image = self._build_global_context_image(
                self._current_image_cutter,
                part,
                patch_metadata=patch_metadata,
                augmented_local_image=augmented_local_image,
            )
            return {
                'local_image': image,
                'global_image': global_image,
                'context_image': global_image,
                'patch_coords_norm': patch_metadata['patch_coords_norm'],
                'patch_coords_px': patch_metadata['patch_coords_px'],
                'source_size_hw': patch_metadata['source_size_hw'],
            }, label

        context_image = self._build_context_crop(
            self._current_image_cutter,
            part,
            coords_px=requested_coords,
        )
        if augmented_local_image is not None:
            context_image = self._inject_local_patch_into_context(
                context_image,
                augmented_local_image,
            )
        return {
            'local_image': image,
            'context_image': context_image,
            'patch_coords_norm': patch_metadata['patch_coords_norm'],
            'patch_coords_px': patch_metadata['patch_coords_px'],
            'source_size_hw': patch_metadata['source_size_hw'],
        }, label
