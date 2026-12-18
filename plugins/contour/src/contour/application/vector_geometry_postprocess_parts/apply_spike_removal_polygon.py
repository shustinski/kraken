"""vector_geometry_postprocess: apply spike removal polygon."""

from __future__ import annotations

from contour._native import backend as _native
from contour.domain import PolygonData


def _interior_turn_angle_rad(prev_b: tuple[float, float], b: tuple[float, float], next_b: tuple[float, float]) -> float:
    return _native.pp_turn(prev_b, b, next_b)


def remove_spikes_from_polygon_ring(
    points: list[tuple[float, float]], min_interior_angle_deg: float
) -> list[tuple[float, float]]:
    return _native.pp_remove_spikes(points, min_interior_angle_deg)


def apply_spike_removal_all(polygons: list[PolygonData], min_interior_angle_deg: float) -> list[PolygonData]:
    return _native.pp_spikes_all(polygons, min_interior_angle_deg)


def apply_spike_removal_for_polygon_ids(
    polygons: list[PolygonData],
    min_interior_angle_deg: float,
    polygon_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_spikes_scoped(polygons, min_interior_angle_deg, polygon_ids)


def drop_polygons_invalid_points_scoped(
    polygons: list[PolygonData],
    affected_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_invalid_scoped(polygons, affected_ids)


def filter_simple_valid_polygons_scoped(
    polygons: list[PolygonData],
    affected_ids: set[int],
) -> list[PolygonData]:
    return _native.pp_usable_scoped(polygons, affected_ids)


def _polygon_ids_in_root_families(polygons: list[PolygonData], root_ids: set[int]) -> set[int]:
    return _native.pp_family_ids(polygons, root_ids)


def _affected_polygon_ids_for_layer_patch(
    polygons: list[PolygonData],
    changed_polygon_ids: set[int],
) -> set[int]:
    return _native.pp_affected_ids(polygons, changed_polygon_ids)


def clip_polygons_to_frame_raster(
    polygons: list[PolygonData], frame_width: int, frame_height: int
) -> list[PolygonData]:
    return _native.pp_clip(polygons, frame_width, frame_height)


def _centroid(points: list[tuple[float, float]]) -> tuple[float, float]:
    return _native.pp_centroid(points)
