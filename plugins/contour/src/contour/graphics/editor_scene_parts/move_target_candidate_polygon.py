"""editor_scene: move target candidate polygon."""

from __future__ import annotations

from math import hypot

from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import (
    QGraphicsItem,
)

from contour._native import backend
from contour.domain import PolygonData
from contour.graphics.editor_scene_parts.module_state import _PICK_CYCLE_DISTANCE
from contour.graphics_items import (
    EditablePolygonItem,
    VertexHandleItem,
)


class MoveTargetCandidatePolygonMixin:
    def _polygon_id_from_item(self, item: QGraphicsItem | None) -> int | None:
        if isinstance(item, VertexHandleItem):
            return item.polygon_id
        if isinstance(item, EditablePolygonItem):
            return item.polygon_id
        if item is not None:
            parent = item.parentItem()
            if isinstance(parent, EditablePolygonItem):
                return parent.polygon_id
        return None

    def _reset_pick_cycle(self) -> None:
        self._pick_cycle_pos = None
        self._pick_cycle_ids = []
        self._pick_cycle_index = 0

    def polygons_at(self, scene_pos: QPointF) -> list[int]:
        ordered: list[int] = []
        seen: set[int] = set()
        for item in self.items(scene_pos):
            polygon_id = self._polygon_id_from_item(item)
            if polygon_id is None or polygon_id in seen:
                continue
            seen.add(polygon_id)
            ordered.append(polygon_id)
        return ordered

    def polygon_at(self, scene_pos: QPointF, *, cycle: bool = False) -> int | None:
        hits = self.polygons_at(scene_pos)
        if not hits:
            self._reset_pick_cycle()
            return None
        if not cycle or len(hits) == 1:
            self._reset_pick_cycle()
            return backend.editor_area_order(self._polygons, hits)[0]

        hits = backend.editor_area_order(self._polygons, hits)
        same_spot = (
            self._pick_cycle_pos is not None
            and hypot(scene_pos.x() - self._pick_cycle_pos.x(), scene_pos.y() - self._pick_cycle_pos.y())
            <= _PICK_CYCLE_DISTANCE
            and hits == self._pick_cycle_ids
        )
        if same_spot:
            self._pick_cycle_index = (self._pick_cycle_index + 1) % len(hits)
        else:
            self._pick_cycle_pos = QPointF(scene_pos)
            self._pick_cycle_ids = list(hits)
            self._pick_cycle_index = 0
        return hits[self._pick_cycle_index]

    def polygon_at_nearest_edge(self, scene_pos: QPointF, tolerance: float) -> int | None:
        hit = self.polygon_at(scene_pos)
        if hit is not None:
            return hit
        return backend.editor_polygon_near_edge(self._polygons, (scene_pos.x(), scene_pos.y()), tolerance)

    @staticmethod
    def _point_near_polygon_bbox(
        polygon: PolygonData,
        x: float,
        y: float,
        padding: float,
    ) -> bool:
        return backend.editor_bbox_near(polygon.bbox, (x, y), padding)

    def _move_target_candidate_polygon_ids(
        self,
        scene_pos: QPointF | None = None,
        *,
        padding: float = 0.0,
    ) -> list[int]:
        nearby_ids = (
            None
            if scene_pos is None
            else self._polygon_spatial_index.query_point(
                scene_pos.x(),
                scene_pos.y(),
                padding=padding,
            )
        )
        candidate_ids: list[int] = []
        if self._selected_polygon_id is not None and (nearby_ids is None or self._selected_polygon_id in nearby_ids):
            candidate_ids.append(self._selected_polygon_id)
        candidate_ids.extend(
            polygon_id
            for polygon_id in sorted(self._selected_polygon_ids)
            if polygon_id != self._selected_polygon_id and (nearby_ids is None or polygon_id in nearby_ids)
        )
        candidate_ids.extend(
            polygon_id
            for polygon_id in sorted(self._polygons)
            if polygon_id not in self._selected_polygon_ids and (nearby_ids is None or polygon_id in nearby_ids)
        )
        return candidate_ids

    def vertex_at(self, scene_pos: QPointF, tolerance: float) -> tuple[int, int] | None:
        ids = self._move_target_candidate_polygon_ids(scene_pos, padding=tolerance)
        return backend.editor_vertex_at(self._polygons, ids, (scene_pos.x(), scene_pos.y()), tolerance)

    def nearest_vertex_in_polygon(self, polygon_id: int, scene_pos: QPointF) -> tuple[int, int] | None:
        return backend.editor_nearest_vertex(self._polygons, [polygon_id], (scene_pos.x(), scene_pos.y()), None)

    def nearest_vertex(self, scene_pos: QPointF, *, max_distance: float | None = None) -> tuple[int, int] | None:
        ids = (
            self._move_target_candidate_polygon_ids(scene_pos, padding=max_distance)
            if max_distance is not None
            else self._move_target_candidate_polygon_ids()
        )
        return backend.editor_nearest_vertex(self._polygons, ids, (scene_pos.x(), scene_pos.y()), max_distance)
