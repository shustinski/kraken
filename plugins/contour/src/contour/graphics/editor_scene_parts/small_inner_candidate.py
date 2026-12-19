"""editor_scene: small inner candidate."""

from __future__ import annotations

from contour._native import backend
from contour.graphics.brush_vector import (
    QUAD_SEGS_BRUSH_DEFAULT,
    tool_geometry,
)


class SmallInnerCandidateMixin:
    _polygon_child_ids_by_parent: dict[int, set[int]]

    def _is_small_inner_candidate(self, points: list[tuple[float, float]], thickness: float | None) -> bool:
        """True when every connected tool region is below min area inside existing metal or void."""

        min_area = float(self._vector_geometry_settings.min_hole_area_to_remove_px2)
        if min_area <= 0.0 or not self._polygons or not points:
            return False
        try:
            candidate_shape = tool_geometry(points, thickness, quad_segs=QUAD_SEGS_BRUSH_DEFAULT)
        except Exception:
            return False
        return backend.vector_small_inner(self._polygons, self._polygon_child_ids_by_parent, candidate_shape, min_area)
