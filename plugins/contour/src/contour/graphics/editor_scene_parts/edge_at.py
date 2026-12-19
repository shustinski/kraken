"""editor_scene: edge at."""

from __future__ import annotations

from PyQt6.QtCore import QPointF

from contour._native import backend
from contour.graphics.tool_mode_logic import (
    is_via_polygon as _is_via_polygon,
)


class EdgeAtMixin:
    def edge_at(
        self,
        scene_pos: QPointF,
        tolerance: float,
        *,
        vertex_tolerance: float | None = None,
    ) -> tuple[int, int] | None:
        ids = self._move_target_candidate_polygon_ids(scene_pos, padding=tolerance)
        return backend.editor_edge_at(
            self._polygons,
            ids,
            (scene_pos.x(), scene_pos.y()),
            tolerance,
            tolerance if vertex_tolerance is None else vertex_tolerance,
        )

    def nearest_edge_in_polygon(self, polygon_id: int, scene_pos: QPointF) -> tuple[int, int] | None:
        return backend.editor_nearest_edge(self._polygons, [polygon_id], (scene_pos.x(), scene_pos.y()), None)

    def nearest_edge(self, scene_pos: QPointF, *, max_distance: float | None = None) -> tuple[int, int] | None:
        ids = (
            self._move_target_candidate_polygon_ids(scene_pos, padding=max_distance)
            if max_distance is not None
            else self._move_target_candidate_polygon_ids()
        )
        return backend.editor_nearest_edge(self._polygons, ids, (scene_pos.x(), scene_pos.y()), max_distance)

    def delete_polygon_at(self, scene_pos: QPointF) -> bool:
        polygon_id = self.polygon_at(scene_pos)
        if polygon_id is None:
            return False
        return self.delete_polygon(polygon_id)

    def delete_via_at(self, scene_pos: QPointF) -> bool:
        polygon_id = self.polygon_at(scene_pos)
        polygon = self._polygons.get(polygon_id) if polygon_id is not None else None
        if polygon is None or not _is_via_polygon(polygon) or not self.polygon_is_deletable(polygon):
            return False
        self.delete_polygon(polygon_id)
        return True
