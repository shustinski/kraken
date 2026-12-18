"""vector_geometry_postprocess: merge candidate roots near."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def _families_mask_overlap(polygons: list[PolygonData], root_a: int, root_b: int) -> bool:
    return _native.pp_overlap(polygons, root_a, root_b)


def _families_mask_overlap_cached(
    root_a: int,
    root_b: int,
    *,
    families: dict[int, list[PolygonData]],
    bboxes: dict[int, tuple[int, int, int, int]],
) -> bool:
    return _native.pp_overlap_cached(root_a, root_b, families, bboxes)


def _merge_candidate_roots_near_polygons(
    polygons: list[PolygonData],
    polygon_ids: set[int],
    *,
    expand_touching_roots: bool = True,
) -> set[int]:
    return _native.pp_near(polygons, polygon_ids, expand_touching_roots)
