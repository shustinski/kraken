"""qt: poll background results."""

from __future__ import annotations
import logging
from concurrent.futures import CancelledError
from queue import Empty
from time import perf_counter
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap

from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady
from kraken_core.frame_matrix.transport import RASTER_PAGE_CELLS

from kraken_core.frame_matrix import profiling
from kraken_core.frame_matrix.qt_parts.viewport_tile_item import FrameCellData


class PollBackgroundResultsMixin:
    _MAX_THUMBNAILS_PER_POLL = 32
    _MAX_GUI_POLL_MS = 8
    _matrix_log = logging.getLogger("kraken.matrix")

    def _poll_background_results(self) -> None:
        if profiling.enabled("matrix_ui"):
            with profiling.region("matrix_ui"):
                self._apply_background_results()
            return
        self._apply_background_results()

    def _apply_background_results(self) -> None:
        if self._background_resources.closed:
            return
        deadline = perf_counter() + self._MAX_GUI_POLL_MS / 1000.0
        previously_loading = tuple(self._raster_pages.windows)
        changed = self._raster_pages.poll(self._report_matrix_error)
        if self._raster_pages.changed_pages:
            size = RASTER_PAGE_CELLS
            span = self._indexed_tile_cells
            dirty = set()
            for x, y in self._raster_pages.changed_pages:
                if not span:
                    break
                top, bottom = sorted(
                    (self._row_for_y(y * size + 1), self._row_for_y(min((y + 1) * size, self.matrix_height)))
                )
                dirty.update(
                    (col, row)
                    for row in range(top // span, bottom // span + 1)
                    for col in range(x * size // span, ((x + 1) * size - 1) // span + 1)
                )
            for key in dirty:
                if (tile := self._visible_tiles.get(key)) is not None:
                    tile.update()
        elif changed:
            self._invalidate_tiles()
        deferred = self._deferred_mosaic_result
        if deferred is not None and any(future.done() for future in previously_loading):
            if self._request_signature(deferred.request) == self._request_signature(self._current_viewport_request()):
                self._request_mosaics(deferred)
            else:
                self._deferred_mosaic_result = None
        while True:
            try:
                error = self._background_resources.errors.get_nowait()
            except Empty:
                break
            self._report_matrix_error(error)
        future = self._viewport_future
        if future is not None and future.done() and self._zoom_destination is None:
            self._viewport_future = None
            completed_signature = self._viewport_future_signature
            self._viewport_future_signature = None
            try:
                if future.cancelled():
                    raise CancelledError()
                result = future.result()
            except CancelledError:
                pass
            except Exception as exc:
                self._report_matrix_error(exc)
            else:
                current_signature = self._request_signature(self._current_viewport_request())
                cancelled = self._viewport_cancellation is not None and self._viewport_cancellation.cancelled
                if cancelled and completed_signature == current_signature:
                    self._viewport_request_deferred = True
                if (
                    not cancelled
                    and result.request.generation == self._viewport_generation
                    and (completed_signature == current_signature or (
                        result.detail_tiles and self._overlapping_detail_request(completed_signature, current_signature)
                    ))
                ):
                    self._apply_viewport_result(result)
                    self._last_applied_signature = completed_signature
                    if completed_signature != current_signature:
                        self._viewport_request_deferred = True
            if self._viewport_request_deferred:
                self._viewport_request_deferred = False
                self._request_visible_viewport()
            else:
                self._set_loading(False)
        completed_cells = []
        processed = 0
        for coordinate, (generation, asset_future) in tuple(self._asset_futures.items()):
            if processed >= self._MAX_THUMBNAILS_PER_POLL or (processed and perf_counter() >= deadline):
                break
            if not asset_future.done():
                continue
            processed += 1
            self._asset_futures.pop(coordinate, None)
            if generation != self._viewport_generation:
                continue
            if asset_future.cancelled():
                continue
            try:
                record = asset_future.result()
                pixmap = self._cached_thumbnail(record.key)
                if pixmap is None:
                    pixmap = QPixmap()
                    if not pixmap.loadFromData(record.payload):
                        if self._thumbnail_batch_profile is not None:
                            self._thumbnail_batch_failed += 1
                            self._thumbnail_batch_error_types["invalid_image_payload"] = (
                                self._thumbnail_batch_error_types.get("invalid_image_payload", 0) + 1
                            )
                        continue
                    self._remember_thumbnail(record.key, pixmap)
                current = self.cell_data(*coordinate)
                completed_cells.append(
                    FrameCellData(
                        current.x,
                        current.y,
                        status=current.status,
                        performer_color=current.performer_color,
                        performer_initials=current.performer_initials,
                        datasets=current.datasets,
                        label=current.label,
                        tooltip=current.tooltip,
                        thumbnail=pixmap,
                        payload=current.payload,
                    )
                )
            except Exception as exc:
                if self._thumbnail_batch_profile is not None:
                    self._thumbnail_batch_failed += 1
                    kind = type(exc).__name__
                    self._thumbnail_batch_error_types[kind] = self._thumbnail_batch_error_types.get(kind, 0) + 1
                self._report_matrix_error(exc)
        self._submit_pending_assets(deadline)
        if completed_cells:
            self.update_cells(completed_cells)
            if self._thumbnail_batch_profile is not None:
                self._thumbnail_batch_completed += len(completed_cells)
        self._apply_mosaic_results(deadline=deadline)
        batch = self._thumbnail_batch_profile
        if (
            batch is not None
            and self._viewport_future is None
            and not self._pending_assets
            and not self._asset_futures
            and not self._mosaic_futures
            and not batch.has_pending
            and not self._viewport_request_timer.isActive()
            and not self._viewport_request_deferred
            and not self._update_scheduled
        ):
            if self._thumbnail_batch_total:
                batch.finish(
                    requested=self._thumbnail_batch_total,
                    completed=self._thumbnail_batch_completed,
                    failed=self._thumbnail_batch_failed,
                    superseded=self._thumbnail_batch_superseded,
                    error_types=self._thumbnail_batch_error_types,
                )
            else:
                batch.cancel()
            self._thumbnail_batch_profile = None
            self._thumbnail_batch_total = 0
            self._thumbnail_batch_completed = 0
            self._thumbnail_batch_failed = 0
            self._thumbnail_batch_superseded = 0
            self._thumbnail_batch_error_types = {}
        if (
            self._viewport_future is None
            and not self._pending_assets
            and not self._asset_futures
            and not self._mosaic_futures
            and self._thumbnail_batch_profile is None
            and not self._raster_pages.active
        ):
            self._result_poll_timer.stop()
        else:
            # Drain a ready batch promptly while yielding between GUI paint budgets.
            can_submit = self._pending_assets and len(self._asset_futures) < self._MAX_ASSETS_IN_FLIGHT
            interval = 1 if can_submit or (processed and self._asset_futures) else 20
            if self._raster_pages.windows or self._raster_pages.visible.intersection(self._raster_pages.pending):
                interval = min(interval, 5)
            if self._result_poll_timer.interval() != interval:
                self._result_poll_timer.setInterval(interval)

    def _report_matrix_error(self, error: BaseException | str) -> None:
        message = str(error)
        if isinstance(error, BaseException):
            self._matrix_log.error("Matrix error: %s", message, exc_info=(type(error), error, error.__traceback__))
        else:
            self._matrix_log.error("Matrix error: %s", message)
        self.errorOccurred.emit(message)

    def _apply_mosaic_results(self, *, deadline: float | None = None) -> None:
        changed = set()
        for key, (generation, asset_future) in tuple(self._mosaic_futures.items()):
            if deadline is not None and perf_counter() >= deadline:
                break
            if not asset_future.done():
                continue
            self._mosaic_futures.pop(key, None)
            if generation != self._viewport_generation:
                continue
            try:
                record = asset_future.result()
                pixmap = QPixmap()
                if not pixmap.loadFromData(record.payload):
                    if self._thumbnail_batch_profile is not None:
                        self._thumbnail_batch_failed += 1
                        self._thumbnail_batch_error_types["invalid_image_payload"] = (
                            self._thumbnail_batch_error_types.get("invalid_image_payload", 0) + 1
                        )
                    continue
                self._mosaic_retry_delay_ms = _MOSAIC_RETRY_MS
                self._mosaic_images.pop(key, None)
                self._mosaic_images[key] = pixmap
                _trim_fine_mosaics(self._mosaic_images, self.BASE_TILE_CELLS)
                changed.add(key[:3])
                if self._thumbnail_batch_profile is not None:
                    self._thumbnail_batch_completed += 1
            except MatrixTileNotReady:
                self._schedule_mosaic_retry(backoff=True)
            except Exception as exc:
                if "not prepared" in str(exc):
                    self._schedule_mosaic_retry(backoff=True)
                    continue
                if _transient_mosaic_error(exc):
                    # A busy or restarting server must not leave the matrix half drawn.
                    self._matrix_log.warning("Matrix mosaic request will be retried: %s", exc)
                    self._schedule_mosaic_retry(backoff=True, minimum_ms=750)
                    continue
                if self._thumbnail_batch_profile is not None:
                    self._thumbnail_batch_failed += 1
                    kind = type(exc).__name__
                    self._thumbnail_batch_error_types[kind] = self._thumbnail_batch_error_types.get(kind, 0) + 1
                self._report_matrix_error(exc)
        if changed:
            self._invalidate_mosaic_tiles(changed)

    def _schedule_mosaic_retry(self, *, backoff: bool = False, minimum_ms: int = 0) -> None:
        delay = max(minimum_ms, int(getattr(self, "_mosaic_retry_delay_ms", _MOSAIC_RETRY_MS)))
        if getattr(self, "_mosaic_retry_scheduled", False):
            return
        if backoff:
            self._mosaic_retry_delay_ms = min(_MOSAIC_RETRY_MAX_MS, delay * 2)
        if profiling.enabled("matrix_tile_timing"):
            futures = getattr(self, "_mosaic_futures", {})
            profiling.timing(
                "matrix_tile_timing",
                "retry_scheduled",
                side="client",
                delay_ms=delay,
                next_delay_ms=int(getattr(self, "_mosaic_retry_delay_ms", delay)),
                waiting=sum(1 for _generation, future in futures.values() if not future.done()),
            )
        self._mosaic_retry_scheduled = True
        generation = getattr(self, "_mosaic_retry_generation", 0) + 1
        self._mosaic_retry_generation = generation
        QTimer.singleShot(delay, lambda: self._retry_mosaics_if_current(generation))

    def _reset_mosaic_retry(self) -> None:
        self._mosaic_retry_generation = getattr(self, "_mosaic_retry_generation", 0) + 1
        self._mosaic_retry_scheduled = False
        self._mosaic_retry_delay_ms = _MOSAIC_RETRY_MS

    def _retry_mosaics_if_current(self, generation: int) -> None:
        if generation == self._mosaic_retry_generation:
            self._retry_mosaics()

    def _retry_mosaics_now(self) -> None:
        profiling.timing(
            "matrix_tile_timing",
            "retry_now",
            side="client",
            reason="tiles_ready_wake",
            backoff_ms=int(getattr(self, "_mosaic_retry_delay_ms", _MOSAIC_RETRY_MS)),
        )
        self._mosaic_retry_generation = getattr(self, "_mosaic_retry_generation", 0) + 1
        self._mosaic_retry_scheduled = False
        self._retry_mosaics()

    def _retry_mosaics(self) -> None:
        self._mosaic_retry_scheduled = False
        if self._background_resources.closed:
            return
        # A ready notice can arrive during zoom or pan, before the metadata
        # for the new viewport. Reusing the old cells at the new zoom can
        # enqueue detailed tiles for the entire previous overview.
        if self._last_applied_signature != self._request_signature(self._current_viewport_request()):
            return
        load_mosaic = self._mosaic_loader()
        if load_mosaic is None or self._thumbnail_cache is None:
            return
        wanted = {(x, y) for x, y, *_ in self._mosaic_requested}
        profiling.timing("matrix_tile_timing", "retry_sent", side="client", tiles=len(wanted))
        self._request_mosaic_tiles(wanted, self._mosaic_requested_cells, self._mosaic_revision, load_mosaic)
        self._result_poll_timer.start()


_FINE_MOSAIC_LIMIT = 384
_MOSAIC_RETRY_MS = 50
_MOSAIC_RETRY_MAX_MS = 30000


def _transient_mosaic_error(exc: BaseException) -> bool:
    """Connection trouble that a later request can get past."""

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ConnectionError, TimeoutError)):
            return True
        if "cannot reach" in str(current).lower():
            return True
        current = current.__cause__ or current.__context__
    return False


def _trim_fine_mosaics(
    images: dict,
    base_cells: int,
    limit: int = _FINE_MOSAIC_LIMIT,
    max_bytes: int = 64 * 1024 * 1024,
) -> None:
    """Bound both fine and coarse decoded mosaics, retaining recent fallbacks."""

    fine = [key for key in images if len(key) >= 3 and int(key[2]) < int(base_cells)]
    for key in fine[: max(0, len(fine) - int(limit))]:
        images.pop(key, None)
    retained_bytes = sum(image.width() * image.height() * max(1, image.depth()) // 8 for image in images.values())
    while images and (len(images) > limit or retained_bytes > max_bytes):
        oldest = next(iter(images))
        image = images.pop(oldest)
        retained_bytes -= image.width() * image.height() * max(1, image.depth()) // 8
