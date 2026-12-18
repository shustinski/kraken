"""Qt adapter for the native contact placement index."""

from __future__ import annotations

from PyQt6.QtCore import QRectF

from contour._native.backend import ContactSpatialIndex
from contour.graphics.editor_scene_parts.module_state import _CONTACT_PASTE_SPATIAL_CELL_SIZE


class _ContactSpatialIndex:
    def __init__(self, minimum_distance: float) -> None:
        self._native = ContactSpatialIndex(float(minimum_distance), _CONTACT_PASTE_SPATIAL_CELL_SIZE)

    def add(self, center_x: float, center_y: float, rect: QRectF) -> None:
        self._native.add(float(center_x), float(center_y), rect.getRect())

    def conflicts(self, center_x: float, center_y: float, rect: QRectF) -> bool:
        return self._native.conflicts(float(center_x), float(center_y), rect.getRect())
