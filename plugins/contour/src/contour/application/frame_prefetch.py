"""Neighborhood of frames that should stay decoded for instant switching."""

from __future__ import annotations


def neighborhood_indices(
    current_index: int,
    frame_count: int,
    *,
    list_radius: int = 2,
    matrix_enabled: bool = False,
    columns: int = 1,
    matrix_row_radius: int = 2,
) -> tuple[int, ...]:
    from .._native.backend import frame_neighbors

    return tuple(frame_neighbors(current_index, frame_count, list_radius, matrix_enabled, columns, matrix_row_radius))
