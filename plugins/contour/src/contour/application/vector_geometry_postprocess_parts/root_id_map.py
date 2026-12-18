"""vector_geometry_postprocess: root id map."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def _stamp_visual_metadata(reference: list[PolygonData], target: list[PolygonData]) -> None:
    return _native.pp_stamp(reference, target)


def _relabel_polygon_ids(polygons: list[PolygonData], *, start_id: int) -> list[PolygonData]:
    return _native.pp_relabel(polygons, start_id)


def _next_polygon_id_after(polygons: list[PolygonData]) -> int:
    return _native.pp_next_id(polygons)


_UnionFind = _native.PostprocessUnionFind


def _children_by_parent(polygons: list[PolygonData]) -> dict[int, list[int]]:
    return _native.pp_children(polygons)


def _pad_bbox(bbox: tuple[int, int, int, int], padding: int) -> tuple[int, int, int, int]:
    return _native.pp_pad(bbox, padding)


def _root_id_map(polygons: list[PolygonData]) -> dict[int, int]:
    return _native.pp_root_map(polygons)


def _root_family_bboxes(polygons: list[PolygonData]) -> dict[int, tuple[int, int, int, int]]:
    return _native.pp_root_boxes(polygons)


def _collect_family(
    polygons: list[PolygonData],
    root_id: int,
    *,
    by_id: dict[int, PolygonData] | None = None,
    children: dict[int, list[int]] | None = None,
) -> list[PolygonData]:
    return _native.pp_collect(polygons, root_id, by_id, children)


def _family_bbox(
    polygons: list[PolygonData],
    root_id: int,
    *,
    by_id: dict[int, PolygonData] | None = None,
    children: dict[int, list[int]] | None = None,
    root_bboxes: dict[int, tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int, int]:
    return _native.pp_family_box(polygons, root_id, by_id, children, root_bboxes)
