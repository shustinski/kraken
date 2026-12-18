"""Windows-compatible adaptation of the Berkeley OWT-UCM hierarchy.

Derived from ``BSR/grouping/lib/contours2ucm.m`` and
``BSR/grouping/source/ucm/ucm_mean_pb.cpp`` by Pablo Arbelaez and
contributors (2009-2010), licensed under AGPL-3.0-or-later. See the
Contour ``THIRD_PARTY_NOTICES.md`` file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class BsrUcmResult:
    """BSR UCM at image resolution plus its complete merge hierarchy."""

    ucm: np.ndarray
    hierarchy: tuple[dict[str, float | int], ...]


def _bsr_normalize(values: np.ndarray) -> np.ndarray:
    from contour._native import backend

    return backend.bsr_normalize(values)


def _boundary_tangent_bins(labels: np.ndarray, bins: int) -> np.ndarray:
    from contour._native import backend

    return backend.bsr_tangent_bins(labels, bins)


def _boundary_records(
    labels: np.ndarray,
    oriented_channels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    from contour._native import backend

    return backend.bsr_boundary_records(labels, oriented_channels)


def build_bsr_ucm(labels: np.ndarray, oriented_channels: np.ndarray) -> BsrUcmResult:
    """Run BSR dynamic mean-boundary agglomeration on an OWT partition."""
    labels = np.asarray(labels, dtype=np.int32)
    channels = np.asarray(oriented_channels, dtype=np.float32)
    if channels.ndim != 3 or channels.shape[1:] != labels.shape:
        raise ValueError("oriented_channels must have shape (orientation, height, width)")
    pairs, totals_lengths, pixel_groups = _boundary_records(labels, channels)
    if pairs.size == 0:
        return BsrUcmResult(np.zeros(labels.shape, dtype=np.float32), ())

    maximum_label = int(labels.max())
    from contour._native import backend

    areas = np.bincount(labels.ravel(), minlength=maximum_label + 1).astype(np.int64)
    raw_levels, raw_hierarchy = backend.bsr_agglomerate(pairs, totals_lengths, areas)

    normalized_levels = _bsr_normalize(raw_levels)
    ucm = backend.bsr_paint_levels(labels.shape, normalized_levels, pixel_groups)
    hierarchy_values = _bsr_normalize(np.asarray([item[3] for item in raw_hierarchy], dtype=np.float64))
    hierarchy = tuple(
        {
            "left": first,
            "right": second,
            "merged": merged,
            "saliency": float(level),
            "area": area,
        }
        for (first, second, merged, _raw_level, area), level in zip(
            raw_hierarchy,
            hierarchy_values,
            strict=True,
        )
    )
    return BsrUcmResult(ucm=ucm, hierarchy=hierarchy)


def cut_bsr_hierarchy(
    labels: np.ndarray,
    hierarchy: tuple[dict[str, float | int], ...],
    level: float,
) -> np.ndarray:
    from contour._native import backend

    return backend.bsr_cut(labels, hierarchy, level)


__all__ = ["BsrUcmResult", "build_bsr_ucm", "cut_bsr_hierarchy"]
