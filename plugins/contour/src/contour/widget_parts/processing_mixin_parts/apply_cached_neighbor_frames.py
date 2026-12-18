"""processing_mixin: apply cached neighbor frames."""
from __future__ import annotations

import logging
from collections import deque
from math import floor
from time import perf_counter
from typing import Any

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QImageReader

from contour.adapters.qt.signal_connection import connect_queued
from contour.widget_parts._imports import (
    Path,
    PolygonData,
    load_polygons_vector,
)

_LOGGER = logging.getLogger(__name__)
_VECTOR_BATCH_SIZE = 32
_VECTOR_WORKERS = 2


class _NeighborVectorSignals(QObject):
    completed = pyqtSignal(object, object)


class _NeighborVectorBatch(QRunnable):
    def __init__(self, request, batch, loader=None):
        super().__init__()
        self.request = request
        self.batch = batch
        # Managed (server-streamed) jobs have no local CIF file: read labels through the
        # same streamed source the frame switch uses. It is RAM-cached and RLock-guarded,
        # so it is safe to call from this worker thread. ``None`` keeps the local reader.
        self.loader = loader
        self.signals = _NeighborVectorSignals()

    def run(self) -> None:
        results = []
        reader = self.loader or load_polygons_vector
        for image_path, cif_path, placeholder in self.batch:
            try:
                # The reader returns an owned list, including on parse-cache hits.
                _reference, image_size, polygons = reader(cif_path)
                for polygon in polygons:
                    polygon.description_is_invalid()
                size = None if image_size is None else (max(1, int(image_size[0])), max(1, int(image_size[1])))
                results.append((image_path, placeholder, (polygons, size)))
            except Exception:
                _LOGGER.exception("Could not load neighbor CIF %s", cif_path)
                results.append((image_path, placeholder, ([], None)))
        self.signals.completed.emit(self.request, results)


class ApplyCachedNeighborFramesMixin:
    def _neighbor_source_size(self: Any, image_path: str, image: object) -> tuple[int, int]:
        normalized = str(Path(image_path))
        cached = getattr(self, "_neighbor_image_dimensions", {}).get(normalized)
        if cached is not None:
            return max(1, int(cached[0])), max(1, int(cached[1]))
        state = getattr(self._workspace, "_state_cache", {}).get(normalized)
        source = getattr(state, "source_image", None) if state is not None else None
        if source is not None:
            height, width = source.shape[:2]
            size = (max(1, int(width)), max(1, int(height)))
            self._neighbor_image_dimensions[normalized] = size
            return size
        reader_size = QImageReader(normalized).size()
        if reader_size.isValid():
            size = (max(1, int(reader_size.width())), max(1, int(reader_size.height())))
            self._neighbor_image_dimensions[normalized] = size
            return size
        if isinstance(image, QImage) and not image.isNull():
            return max(1, image.width()), max(1, image.height())
        width = int(getattr(image, "shape", (1, 1))[1]) if hasattr(image, "shape") else 1
        height = int(getattr(image, "shape", (1, 1))[0]) if hasattr(image, "shape") else 1
        return max(1, width), max(1, height)

    def _neighbor_frame_vectors(self: Any, image_path: str) -> tuple[list[PolygonData], tuple[int, int] | None]:
        if not self._neighbor_vectors_enabled():
            return [], None
        normalized = str(Path(image_path))
        state = self._workspace.cached_state(normalized)
        if state is not None and (state.recognition_produced or state.polygons_dirty):
            source = state.source_image
            source_size = None if source is None else (int(source.shape[1]), int(source.shape[0]))
            # Neighbor rendering is read-only, just like the CIF cache below.
            # Stable objects let the scene reuse overlays while the view pans.
            return state.polygons, source_size
        cache = getattr(self, "_neighbor_vector_cache", {})
        cached = cache.get(normalized)
        if cached is not None:
            return cached
        self._neighbor_vector_cache = cache
        if not hasattr(self, "_neighbor_vector_waiting"):
            self._prepare_neighbor_vector_loads(getattr(self, "_neighbor_frame_specs", ()))
        if normalized not in self._neighbor_vector_waiting_paths and normalized not in cache:
            self._neighbor_vector_waiting.append(normalized)
            self._neighbor_vector_waiting_paths.add(normalized)
        self._start_neighbor_vector_batches()
        return cache.get(normalized, ([], None))

    def _prepare_neighbor_vector_loads(self: Any, visible_specs) -> None:
        if not self._neighbor_vectors_enabled():
            return
        all_specs = getattr(self, "_neighbor_frame_specs", ())
        if not hasattr(self, "_neighbor_vector_jobs"):
            self._neighbor_vector_jobs = {}
            self._neighbor_vector_pool = QThreadPool(self)
            self._neighbor_vector_pool.setMaxThreadCount(_VECTOR_WORKERS)
        if (getattr(self, "_neighbor_vector_visible_specs", None) is visible_specs
                and getattr(self, "_neighbor_vector_all_specs", None) is all_specs):
            return
        self._neighbor_vector_visible_specs = visible_specs
        self._neighbor_vector_all_specs = all_specs
        cache = self._neighbor_vector_cache
        self._neighbor_vector_waiting = deque(
            path for _column, _row, path in visible_specs if path not in cache
        )
        self._neighbor_vector_waiting_paths = set(self._neighbor_vector_waiting)
        self._start_neighbor_vector_batches()

    def _start_neighbor_vector_batches(self: Any) -> None:
        if getattr(self, "_closing", False):
            self._neighbor_vector_waiting.clear()
            self._neighbor_vector_waiting_paths.clear()
            return
        if (not self._neighbor_sync_is_current() or not self._neighbor_vectors_enabled()
                or getattr(self, "_neighbor_vector_start_scheduled", False)):
            return
        cache = self._neighbor_vector_cache
        deadline = perf_counter() + 0.003
        while self._neighbor_vector_waiting and len(self._neighbor_vector_jobs) < _VECTOR_WORKERS:
            batch = []
            while (self._neighbor_vector_waiting and len(batch) < _VECTOR_BATCH_SIZE
                   and perf_counter() < deadline):
                path = self._neighbor_vector_waiting.popleft()
                self._neighbor_vector_waiting_paths.discard(path)
                if path in cache:
                    continue
                state = self._workspace.cached_state(path)
                if state is not None and (state.recognition_produced or state.polygons_dirty):
                    continue
                placeholder = ([], None)
                cache[path] = placeholder
                cif_path = self._find_matching_cif_path(path)
                if cif_path:
                    batch.append((path, cif_path, placeholder))
            if batch:
                request = object()
                self._neighbor_vector_jobs[request] = (self._neighbor_frame_specs, cache)
                worker = _NeighborVectorBatch(request, batch, getattr(self, "_source_cif_loader", None))
                connect_queued(worker.signals.completed, self._on_neighbor_vector_batch_loaded)
                self._neighbor_vector_pool.start(worker)
            if self._neighbor_vector_waiting and perf_counter() >= deadline:
                self._neighbor_vector_start_scheduled = True
                QTimer.singleShot(0, self._resume_neighbor_vector_batches)
                return

    def _resume_neighbor_vector_batches(self: Any) -> None:
        self._neighbor_vector_start_scheduled = False
        self._start_neighbor_vector_batches()
        if not self._neighbor_vector_waiting and not self._neighbor_vector_jobs:
            self._schedule_neighbor_frame_apply(delay_ms=16)

    def _on_neighbor_vector_batch_loaded(self: Any, request, results) -> None:
        specs, original_cache = self._neighbor_vector_jobs.pop(request)
        cache = self._neighbor_vector_cache
        current = specs is self._neighbor_frame_specs and self._neighbor_sync_is_current()
        changed = False
        for path, placeholder, loaded in results:
            # Existing pop/clear invalidations also retire pending reads, even
            # when a replacement CIF has the same path as its predecessor.
            if cache is not original_cache or cache.get(path) is not placeholder:
                continue
            if current:
                cache[path] = loaded
                changed = True
            else:
                cache.pop(path)
                changed = True
        limit = max(256, len(getattr(self, "_neighbor_frame_specs", ())))
        while len(cache) > limit:
            cache.pop(next(iter(cache)))
        if changed:
            self._schedule_neighbor_frame_apply(delay_ms=16)
        if self._neighbor_vector_all_specs is self._neighbor_frame_specs:
            self._start_neighbor_vector_batches()

    def _on_neighbor_view_changed(self: Any, *_args) -> None:
        if self._neighbor_frames_enabled() and self._neighbor_sync_is_current():
            specs = self._visible_neighbor_specs()
            if (
                specs is getattr(self, "_neighbor_applied_specs", None)
                and self._neighbor_preview_max_dimension() == getattr(self, "_neighbor_applied_preview_size", None)
            ):
                return
            timer = getattr(self, "_neighbor_apply_timer", None)
            if timer is None or not timer.isActive():
                self._schedule_neighbor_frame_apply(delay_ms=16)

    def _visible_neighbor_specs(self: Any) -> list[tuple[int, int, str]]:
        view = self.polygon_editor
        main = view._editor_scene.main_image_rect()
        overlap = max(0.0, min(float(self.neighbor_overlap_spin.value()), min(main.width(), main.height()) - 1.0))
        step_x, step_y = max(1.0, main.width() - overlap), max(1.0, main.height() - overlap)
        visible = view.mapToScene(view.viewport().rect()).boundingRect()
        # One frame of overscan prevents empty strips while dragging the field.
        visible.adjust(-step_x, -step_y, step_x, step_y)
        lookup = getattr(self, "_neighbor_spec_lookup", None)
        limits = getattr(self, "_neighbor_field_range", None)
        if lookup is None or limits is None or getattr(self, "_neighbor_spec_source", None) is not self._neighbor_frame_specs:
            return [
                (column, row, path) for column, row, path in self._neighbor_frame_specs
                if column * step_x <= visible.right() and column * step_x + main.width() >= visible.left()
                and row * step_y <= visible.bottom() and row * step_y + main.height() >= visible.top()
            ]
        min_col, max_col, min_row, max_row = limits
        first_col = max(min_col, floor((visible.left() - main.width()) / step_x))
        last_col = min(max_col, floor(visible.right() / step_x))
        first_row = max(min_row, floor((visible.top() - main.height()) / step_y))
        last_row = min(max_row, floor(visible.bottom() / step_y))
        key = id(lookup), first_col, last_col, first_row, last_row
        if key == getattr(self, "_neighbor_visible_specs_key", None):
            return self._neighbor_visible_specs_cache
        specs = [
            (column, row, lookup[column, row])
            for row in range(first_row, last_row + 1)
            for column in range(first_col, last_col + 1)
            if (column, row) in lookup
        ]
        self._neighbor_visible_specs_key = key
        self._neighbor_visible_specs_cache = specs
        return specs

    def _apply_cached_neighbor_frames(self: Any) -> None:
        if getattr(self, "_closing", False):
            self._neighbor_frame_preparation = None
            return
        if not self._neighbor_frames_enabled():
            self._neighbor_sync_image_path = None
            self._neighbor_frame_specs = []
            self._neighbor_queued_paths.clear()
            self.polygon_editor.set_neighbor_frames([], 0.0, 0, False)
            return
        if not self._neighbor_sync_is_current():
            return
        include_vectors = self._neighbor_vectors_enabled()
        visible_specs = self._visible_neighbor_specs()
        if include_vectors:
            self._prepare_neighbor_vector_loads(visible_specs)
        self._neighbor_visible_count = len(visible_specs)
        preview_size = self._neighbor_preview_max_dimension()
        self._neighbor_applied_specs = visible_specs
        self._neighbor_applied_preview_size = preview_size
        key = visible_specs, preview_size, include_vectors
        preparation = getattr(self, "_neighbor_frame_preparation", None)
        revision = getattr(self, "_neighbor_content_revision", 0)
        if preparation is None or preparation[0] != key:
            cursor, frames, started_revision = 0, [], revision
        else:
            _key, cursor, frames, started_revision = preparation
        deadline = perf_counter() + 0.003
        while cursor < len(visible_specs):
            if len(visible_specs) >= 64 and cursor and perf_counter() >= deadline:
                self._neighbor_frame_preparation = key, cursor, frames, started_revision
                timer = getattr(self, "_neighbor_apply_timer", None)
                if timer is None:
                    QTimer.singleShot(0, self._apply_cached_neighbor_frames)
                else:
                    timer.start(0)
                return
            column_offset, row_offset, image_path = visible_specs[cursor]
            cursor += 1
            image = self._try_load_neighbor_preview_image(image_path)
            if image is None:
                self._queue_neighbor_frame_load(image_path)
                continue
            if isinstance(image, QImage) and max(image.width(), image.height()) < preview_size:
                known_size = self._neighbor_image_dimensions.get(str(Path(image_path)))
                if known_size is None or max(known_size) > max(image.width(), image.height()):
                    self._queue_neighbor_frame_load(image_path)
            source_size = self._neighbor_source_size(image_path, image)
            polygons: list[PolygonData] = []
            if include_vectors:
                polygons, vector_source_size = self._neighbor_frame_vectors(image_path)
                if vector_source_size is not None:
                    source_size = vector_source_size
            frames.append((column_offset, row_offset, image, image_path, polygons, source_size))
        self._neighbor_frame_preparation = None
        if started_revision != getattr(self, "_neighbor_content_revision", 0):
            timer = getattr(self, "_neighbor_apply_timer", None)
            if timer is not None:
                timer.start(0)
        if not frames and bool(getattr(self, "_neighbor_queued_paths", set())):
            self.polygon_editor._refresh_neighbor_viewport()
            return
        self.polygon_editor.set_neighbor_frames(
            frames,
            float(self.neighbor_opacity_spin.value()),
            int(self.neighbor_overlap_spin.value()),
            True,
        )
        if not (
            getattr(self, "_neighbor_queued_paths", set())
            or getattr(self, "_neighbor_vector_jobs", None)
            or getattr(self, "_neighbor_vector_waiting", None)
        ):
            current_path = self._workspace.current_image_path
            session = (
                self._frame_switch_profile_for_path(str(current_path))
                if current_path
                else None
            )
            if session is not None:
                session.complete_pending("neighbor_sync", suffix="_applied")

    def _center_editor_on_current_main_image(self: Any, *, force: bool = False) -> None:
        if not hasattr(self, "polygon_editor") or not self._workspace.current_image_path:
            return
        if self._should_preserve_editor_view_position(self._workspace.current_image_path):
            return
        if not self.polygon_editor.should_auto_reposition_view(force=force):
            return
        if self.polygon_editor.pyramid_mode_enabled():
            frame_id = self._image_path_index(self._workspace.current_image_path)
            self.polygon_editor.set_current_frame_id(frame_id, center=True, emit_signal=False)
            return
        self.polygon_editor.center_main_image()

    def _should_preserve_editor_view_position(self: Any, image_path: str | None) -> bool:
        preserve_path = str(getattr(self, "_preserve_editor_view_position_path", "") or "")
        return bool(
            preserve_path
            and image_path
            and str(Path(image_path)) == str(Path(preserve_path))
        )
