"""processing_mixin: sync neighbor frames."""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QRectF

from contour.widget_parts._imports import (
    Path,
    QTimer,
)


class SyncNeighborFramesMixin:
    def _sync_neighbor_frames(self: Any) -> None:
        if not hasattr(self, "polygon_editor"):
            return
        if (
            self._neighbor_frames_enabled()
            and hasattr(self, "_ensure_neighbor_pyramid_or_prompt")
            and not bool(getattr(self, "_restoring_display_settings", False))
            and bool(self.isVisible())
        ) and not self._ensure_neighbor_pyramid_or_prompt():
            return
        current_path = self._workspace.current_image_path
        session = (
            self._frame_switch_profile_for_path(str(current_path))
            if current_path
            else None
        )
        if session is not None:
            session.mark_pending("neighbor_sync")
        if not self._neighbor_frames_enabled():
            self._neighbor_sync_image_path = None
            self._neighbor_frame_specs = []
            self._neighbor_queued_paths.clear()
            timer = getattr(self, "_neighbor_apply_timer", None)
            if timer is not None:
                timer.stop()
            store = getattr(self, "_pyramid_frame_store", None)
            image_paths = self._ordered_workspace_image_paths()
            frame_id = self._image_path_index(current_path) if current_path else None
            self.polygon_editor.set_pyramid_frame_store(
                store,
                frame_count=len(image_paths),
                columns=max(1, int(self.neighbor_columns_spin.value()))
                if hasattr(self, "neighbor_columns_spin")
                else 1,
                current_frame_id=frame_id,
                enabled=False,
            )
            self.polygon_editor.set_neighbor_frames([], 0.0, 0, False)
            if session is not None:
                session.complete_pending("neighbor_sync", suffix="_disabled")
            QTimer.singleShot(0, self._center_editor_on_current_main_image)
            return
        image_paths = self._ordered_workspace_image_paths()
        mapping = getattr(self, "_image_path_to_index", {})
        normalized_current_path = current_path or ""
        if normalized_current_path and normalized_current_path not in mapping:
            normalized_current_path = str(Path(current_path))
        if not normalized_current_path or normalized_current_path not in mapping:
            self._neighbor_sync_image_path = None
            self._neighbor_frame_specs = []
            self._neighbor_queued_paths.clear()
            timer = getattr(self, "_neighbor_apply_timer", None)
            if timer is not None:
                timer.stop()
            self.polygon_editor.set_neighbor_frames([], 0.0, 0, False)
            if session is not None:
                session.complete_pending("neighbor_sync", suffix="_no_current")
            QTimer.singleShot(0, self._center_editor_on_current_main_image)
            return
        current_index = image_paths.index(normalized_current_path)
        columns = max(1, int(self.neighbor_columns_spin.value()))
        current_row = current_index // columns
        current_column = current_index % columns
        previous_sync_path = getattr(self, "_neighbor_sync_image_path", None)
        self._neighbor_sync_image_path = normalized_current_path
        if str(previous_sync_path or "") != normalized_current_path:
            self._neighbor_queued_paths.clear()
            timer = getattr(self, "_neighbor_apply_timer", None)
            if timer is not None:
                timer.stop()
        scene = self.polygon_editor._editor_scene
        scene._pending_neighbor_frames = None
        if not bool(getattr(self, "_follow_reanchor_in_place", False)):
            scene.clear_neighbor_frames()
        specs: list[tuple[int, int, str]] = []
        for index, image_path in enumerate(image_paths):
            if index != current_index:
                row, column = divmod(index, columns)
                specs.append((column - current_column, row - current_row, str(Path(image_path))))
        main = scene.main_image_rect()
        overlap = max(0.0, min(float(self.neighbor_overlap_spin.value()), min(main.width(), main.height()) - 1.0))
        step_x, step_y = max(1.0, main.width() - overlap), max(1.0, main.height() - overlap)
        rows = (len(image_paths) + columns - 1) // columns
        scene._neighbor_field_bounds = QRectF(
            -current_column * step_x, -current_row * step_y,
            (min(columns, len(image_paths)) - 1) * step_x + main.width(),
            (rows - 1) * step_y + main.height(),
        )
        if not getattr(self, "_neighbor_view_connected", False) and hasattr(self, "_on_neighbor_view_changed"):
            self.polygon_editor.horizontalScrollBar().valueChanged.connect(self._on_neighbor_view_changed)
            self.polygon_editor.verticalScrollBar().valueChanged.connect(self._on_neighbor_view_changed)
            self.polygon_editor.zoomChanged.connect(self._on_neighbor_view_changed)
            self._neighbor_view_connected = True
        self._neighbor_frame_specs = specs
        self._neighbor_spec_source = specs
        self._neighbor_spec_lookup = {(column, row): path for column, row, path in specs}
        self._neighbor_field_range = (-current_column, columns - current_column - 1, -current_row, rows - current_row - 1)
        self._neighbor_failed_paths = set()
        spec_paths = {path for _column_offset, _row_offset, path in specs}
        self._neighbor_spec_paths = spec_paths
        self._neighbor_queued_paths.intersection_update(spec_paths)
        self._apply_cached_neighbor_frames()
        self._follow_reanchor_in_place = False
        if session is not None and not getattr(self, "_neighbor_queued_paths", set()):
            session.complete_pending("neighbor_sync", suffix="_cached_only")
