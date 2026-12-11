"""qt: construction 2."""

from __future__ import annotations
import math
import weakref
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from time import monotonic
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QWidget,
)
from kraken_core.frame_matrix.cache import ThumbnailCacheCoordinator
from kraken_core.frame_matrix import profiling
from kraken_core.frame_matrix.models import (
    LodBand,
    MatrixBounds,
    MatrixSession,
    MatrixViewportRequest,
    MatrixViewportResult,
)
from kraken_core.frame_matrix.ports import CancellationFlag, MatrixAssetSource, MatrixDataSource, MatrixLayerRenderer
from kraken_core.frame_matrix.qt_renderers import DEFAULT_RENDERERS
from kraken_core.frame_matrix.storage import StoreCapability, StoreNamespace, StorePolicy, ThumbnailKey, ThumbnailStore

from kraken_core.frame_matrix.qt_parts.module_state import GridOrientation
from kraken_core.frame_matrix.qt_parts.background_resources import MatrixBackgroundResources


def _scroll_span(low: int, high: int, direction: int, limit: int) -> tuple[int, int]:
    if not direction:
        return low, high
    step = 4
    lead = min(8, high - low + 1)
    return (
        max(1, ((low - 1) // step) * step + 1 - (lead if direction < 0 else 0)),
        min(limit, ((high + step - 1) // step) * step + (lead if direction > 0 else 0)),
    )


class Construction2Mixin:
    _MAX_ASSETS_IN_FLIGHT = 64
    _MAX_DECODED_THUMBNAILS = 4096
    _MAX_DECODED_THUMBNAIL_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        width: int = 1,
        height: int = 1,
        orientation: GridOrientation | str = GridOrientation.Y_DOWN,
        parent: QWidget | None = None,
        *,
        data_source: MatrixDataSource | None = None,
        asset_source: MatrixAssetSource | None = None,
        thumbnail_store: ThumbnailStore | None = None,
    ) -> None:
        super().__init__(width, height, orientation, parent)
        self._matrix_session: MatrixSession | None = None
        self._data_source = data_source
        self._asset_source = asset_source
        self._thumbnail_store = thumbnail_store
        self._thumbnail_cache: ThumbnailCacheCoordinator | None = None
        self._decoded_thumbnail_bytes = 0
        self._decoded_thumbnails: OrderedDict[ThumbnailKey, QPixmap] = OrderedDict()
        self._cell_thumbnail_keys: dict[tuple[int, int], ThumbnailKey] = {}
        self._renderers: list[MatrixLayerRenderer] = [renderer() for renderer in DEFAULT_RENDERERS]
        self._viewport_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="kraken-matrix-viewport")
        self._background_resources = MatrixBackgroundResources(self._viewport_executor)
        self._raster_pages = self._background_resources.raster
        self.destroyed.connect(self._background_resources.close)
        weakref.finalize(self, self._background_resources.close)
        self._viewport_future: Future[MatrixViewportResult] | None = None
        self._viewport_cancellation: CancellationFlag | None = None
        self._viewport_future_signature: tuple[object, ...] | None = None
        self._last_applied_signature: tuple[object, ...] | None = None
        self._viewport_request_deferred = False
        self._deferred_mosaic_result = None
        self._metadata_wait_started = None
        self._viewport_generation = 0
        self._loading = False
        self._pending_assets = deque()
        self._asset_futures: dict[tuple[int, int], tuple[int, Future]] = {}
        self._mosaic_futures: dict[tuple[object, ...], tuple[int, Future]] = {}
        self._mosaic_images: dict[tuple[object, ...], QPixmap] = {}
        self._mosaic_requested: set[tuple[object, ...]] = set()
        self._mosaic_requested_cells = 0
        self._mosaic_revision = ""
        self._thumbnail_batch_profile: profiling.ThumbnailBatchProfile | None = None
        self._thumbnail_batch_total = 0
        self._thumbnail_batch_completed = 0
        self._thumbnail_batch_failed = 0
        self._thumbnail_batch_superseded = 0
        self._thumbnail_batch_error_types: dict[str, int] = {}
        self._viewport_request_timer = QTimer(self)
        self._viewport_request_timer.setSingleShot(True)
        self._viewport_request_timer.timeout.connect(self._request_visible_viewport)
        self._result_poll_timer = QTimer(self)
        self._result_poll_timer.setInterval(20)
        self._result_poll_timer.timeout.connect(self._poll_background_results)
        self.viewportChanged.connect(self._schedule_viewport_request)
        self.lodChanged.connect(self._schedule_viewport_request)

    def set_data_source(
        self,
        data_source: MatrixDataSource | None,
        *,
        asset_source: MatrixAssetSource | None = None,
    ) -> None:
        self._zoom_raster = None
        self._deferred_mosaic_result = None
        self._raster_pages.reset()
        if self._viewport_cancellation is not None:
            self._viewport_cancellation.cancel()
        if data_source is not self._data_source:
            self._abandon_background_work()
            self._clear_decoded_thumbnails()
            self._cell_thumbnail_keys.clear()
            self._mosaic_images.clear()
            self.clear_cells()
        self._pending_assets.clear()
        self._mosaic_requested.clear()
        self._viewport_generation += 1
        if self._thumbnail_batch_profile is not None:
            self._thumbnail_batch_profile.cancel()
        self._thumbnail_batch_profile = profiling.begin_thumbnail_batch()
        self._thumbnail_batch_total = 0
        self._thumbnail_batch_completed = 0
        self._thumbnail_batch_failed = 0
        self._thumbnail_batch_superseded = 0
        self._thumbnail_batch_error_types = {}
        self._last_applied_signature = None
        self._data_source = data_source
        if asset_source is not None:
            self._asset_source = asset_source
        self._schedule_viewport_request(immediate=True)

    def set_session(
        self,
        session: MatrixSession,
        *,
        data_source: MatrixDataSource | None = None,
        asset_source: MatrixAssetSource | None = None,
    ) -> None:
        if self._viewport_cancellation is not None:
            self._viewport_cancellation.cancel()
        previous_session = self._matrix_session
        same_project = previous_session is not None and previous_session.namespace == session.namespace
        same_content = (
            same_project
            and bool(session.source_revision)
            and previous_session.source_revision == session.source_revision
            and self.matrix_size() == (session.width, session.height)
            and self.orientation().value == session.orientation.value
            and (data_source is None or data_source is self._data_source)
            and (asset_source is None or asset_source is self._asset_source)
        )
        if not same_project:
            self._clear_decoded_thumbnails()
        self._pending_assets.clear()
        self._mosaic_requested.clear()
        self._viewport_generation += 1
        if self._thumbnail_batch_profile is not None:
            self._thumbnail_batch_profile.cancel()
        self._thumbnail_batch_profile = profiling.begin_thumbnail_batch()
        self._thumbnail_batch_total = 0
        self._thumbnail_batch_completed = 0
        self._thumbnail_batch_failed = 0
        self._thumbnail_batch_superseded = 0
        self._thumbnail_batch_error_types = {}
        self._last_applied_signature = None
        self._viewport_request_deferred = False
        self._matrix_session = session
        self._deferred_mosaic_result = None
        self._scroll_center = None
        self._jump_destination = False
        self._scroll_direction = (0, 0)
        if data_source is not None:
            self._data_source = data_source
        if asset_source is not None:
            self._asset_source = asset_source
        if (
            self.matrix_size() != (session.width, session.height)
            or self.orientation().value != session.orientation.value
        ):
            self.set_matrix_size(session.width, session.height, session.orientation)
        if not same_content:
            self._abandon_background_work()
            self._zoom_raster = None
            self._raster_pages.reset()
            self.clear_cells()
            self._cell_thumbnail_keys.clear()
            self._mosaic_images.clear()
        if self._thumbnail_cache is not None and not same_project:
            self._thumbnail_cache.close()
            self._thumbnail_cache = None
            self._background_resources.cache = None
        if self._thumbnail_store is not None and self._thumbnail_cache is None:
            self._thumbnail_store.open(
                StoreNamespace(
                    plugin="matrix",
                    project=session.namespace,
                    generation="v1",
                ),
                StorePolicy(max_entry_bytes=9 * 1024**2),
            )
            self._thumbnail_cache = ThumbnailCacheCoordinator(
                self._thumbnail_store,
                error_handler=self._background_resources.errors.put,
            )
            self._background_resources.cache = self._thumbnail_cache
        self.sessionChanged.emit(session)
        self._schedule_viewport_request(immediate=True)

    def session(self) -> MatrixSession | None:
        return self._matrix_session

    def _abandon_background_work(self) -> None:
        """Drop queued tile work of the previous content.

        Sources resolve their layer when a request runs, so a request queued for
        the previous content would otherwise fetch the new content and cache it
        under the previous content's key.
        """

        if self._thumbnail_cache is not None:
            self._thumbnail_cache.change_generation()
        self._mosaic_futures.clear()
        self._reset_mosaic_retry()

    def register_layer_renderer(self, renderer: MatrixLayerRenderer) -> None:
        if renderer not in self._renderers:
            self._renderers.append(renderer)
            self._invalidate_tiles()

    def remove_layer_renderer(self, renderer: MatrixLayerRenderer) -> None:
        if renderer in self._renderers:
            self._renderers.remove(renderer)
            self._invalidate_tiles()

    def clear_thumbnail_cache(self) -> None:
        self._zoom_raster = None
        self._raster_pages.reset()
        self._invalidate_tiles()
        if self._thumbnail_cache is not None:
            self._thumbnail_cache.change_generation()
        self._clear_decoded_thumbnails()
        if self._thumbnail_cache is not None:
            self._thumbnail_cache.clear_ram()
        if self._thumbnail_store is None:
            return
        self._thumbnail_store.clear_namespace()

    def reload_generated_thumbnails(self) -> None:
        self.clear_thumbnail_cache()
        self._pending_assets.clear()
        self._asset_futures.clear()
        self._mosaic_futures.clear()
        self._mosaic_images.clear()
        self._cell_thumbnail_keys.clear()
        self._last_applied_signature = None
        self.clear_cells()
        self._schedule_viewport_request(immediate=True)

    def _cached_thumbnail(self, key: ThumbnailKey) -> QPixmap | None:
        pixmap = self._decoded_thumbnails.get(key)
        if pixmap is not None:
            self._decoded_thumbnails.move_to_end(key)
        return pixmap

    def _clear_decoded_thumbnails(self) -> None:
        self._decoded_thumbnails.clear()
        self._decoded_thumbnail_bytes = 0

    @staticmethod
    def _pixmap_bytes(image: QPixmap) -> int:
        return image.width() * image.height() * max(1, image.depth()) // 8

    def _remember_thumbnail(self, key: ThumbnailKey, pixmap: QPixmap) -> None:
        previous = self._decoded_thumbnails.pop(key, None)
        if previous is not None:
            self._decoded_thumbnail_bytes -= self._pixmap_bytes(previous)
        self._decoded_thumbnails[key] = pixmap
        self._decoded_thumbnail_bytes += self._pixmap_bytes(pixmap)
        while self._decoded_thumbnails and (
            len(self._decoded_thumbnails) > self._MAX_DECODED_THUMBNAILS
            or self._decoded_thumbnail_bytes > self._MAX_DECODED_THUMBNAIL_BYTES
        ):
            _, old_image = self._decoded_thumbnails.popitem(last=False)
            self._decoded_thumbnail_bytes -= self._pixmap_bytes(old_image)

    def semantic_lod(self) -> LodBand:
        session = self._matrix_session
        del session
        zoom = self.zoom_factor()
        if zoom < self.CELLS_LOD:
            return LodBand.OVERVIEW
        if zoom < self.DETAILS_LOD:
            return LodBand.CELLS
        if zoom < 1.5:
            return LodBand.PREVIEWS
        if zoom < 2.5:
            return LodBand.DETAILS
        return LodBand.SUBCELLS

    def _schedule_viewport_request(self, *_args: object, immediate: bool = False) -> None:
        if self._background_resources.closed or self._data_source is None or self._matrix_session is None:
            return
        bounds = self._visible_matrix_bounds()
        center = (bounds.x1 + bounds.x2, bounds.y1 + bounds.y2)
        previous_center = getattr(self, "_scroll_center", None)
        if previous_center is not None and previous_center != center:
            delta_x, delta_y = center[0] - previous_center[0], center[1] - previous_center[1]
            if abs(delta_x) >= 2 * bounds.width or abs(delta_y) >= 2 * bounds.height:
                self._scroll_direction = (0, 0)
                self._jump_destination = True
            else:
                self._jump_destination = False
                self._scroll_direction = ((delta_x > 0) - (delta_x < 0), (delta_y > 0) - (delta_y < 0))
        self._scroll_center = center
        if self._viewport_cancellation is not None:
            current = self._request_signature(self._current_viewport_request())
            previous = self._viewport_future_signature
            if current != previous and not self._overlapping_detail_request(previous, current):
                self._viewport_cancellation.cancel()
        if immediate or not self._viewport_request_timer.isActive():
            self._viewport_request_timer.start(0 if immediate or self._jump_destination else 16)

    def _visible_matrix_bounds(self, visible=None) -> MatrixBounds:
        visible = self.visible_scene_rect() if visible is None else visible
        first_column = max(0, int(math.floor(visible.left() / self._pitch_x)) - 1)
        last_column = min(self.matrix_width - 1, int(math.floor(visible.right() / self._pitch_x)) + 1)
        first_row = max(0, int(math.floor(visible.top() / self._pitch_y)) - 1)
        last_row = min(self.matrix_height - 1, int(math.floor(visible.bottom() / self._pitch_y)) + 1)
        first_y = self._y_for_row(first_row)
        last_y = self._y_for_row(last_row)
        return MatrixBounds(
            first_column + 1,
            min(first_y, last_y),
            last_column + 1,
            max(first_y, last_y),
        )

    def _request_lod(self) -> int:
        zoom = max(self._zoom_animation_target if self._zoom_destination is not None else self.zoom_factor(), self.MIN_ZOOM)
        if zoom >= self.CELLS_LOD:
            return 0
        return min(24, max(1, int(math.ceil(math.log2(self.CELLS_LOD / zoom)))))

    def _current_viewport_request(self) -> MatrixViewportRequest:
        bounds = self._visible_matrix_bounds(self._zoom_destination) if self._zoom_destination is not None else self._visible_matrix_bounds()
        detail = self._request_mosaic_span() == 1
        dx, dy = getattr(self, "_scroll_direction", (0, 0))
        if detail and (dx or dy) and self._zoom_destination is None:
            # During a pan the next cells enter through the leading edge.
            # Keep the perpendicular span tight to avoid spending the request
            # on rows or columns the user is not scrolling toward.
            left, right = _scroll_span(bounds.x1, bounds.x2, dx, self.matrix_width)
            top, bottom = _scroll_span(bounds.y1, bounds.y2, dy, self.matrix_height)
            aligned = MatrixBounds(left, top, right, bottom)
            if aligned.frame_count <= 128:
                bounds = aligned
        elif detail and not getattr(self, "_jump_destination", False) and self._zoom_destination is None:
            # Cover adjacent cells before the first movement in any direction.
            for margin in (3, 2, 1):
                nearby = MatrixBounds(max(1, bounds.x1-margin), max(1, bounds.y1-margin),
                                      min(self.matrix_width, bounds.x2+margin), min(self.matrix_height, bounds.y2+margin))
                if nearby.frame_count <= 128:
                    bounds = nearby
                    break
        return MatrixViewportRequest(
            bounds,
            lod=self._request_lod(),
            generation=self._viewport_generation,
            asset_width=max(1, int(self._cell_w)),
            asset_height=max(1, int(self._cell_h)),
            single_frame_tiles=detail,
        )

    @staticmethod
    def _overlapping_detail_request(previous, current) -> bool:
        if previous is None or previous[-1] != 1 or previous[:2] != current[:2] or previous[6:] != current[6:]:
            return False
        return MatrixBounds(*previous[2:6]).intersects(MatrixBounds(*current[2:6]))

    def _request_mosaic_span(self):
        if self._mosaic_loader() is None:
            return None
        if self._zoom_destination is not None:
            return self._mosaic_tile_cells(self._zoom_animation_target)
        return self._mosaic_tile_cells()

    def _request_signature(self, request: MatrixViewportRequest) -> tuple[object, ...]:
        bounds = request.bounds
        return (
            request.generation,
            request.lod,
            bounds.x1,
            bounds.y1,
            bounds.x2,
            bounds.y2,
            request.asset_width,
            request.asset_height,
            self._request_mosaic_span(),
        )

    def _request_visible_viewport(self) -> None:
        if self._background_resources.closed or self._data_source is None or self._matrix_session is None:
            return
        request = self._current_viewport_request()
        signature = self._request_signature(request)
        reader = getattr(self._data_source, "load_raster_page", None)
        self._raster_pages.window_reader = getattr(self._data_source, "load_raster_window", None)
        self._raster_pages.index_reader = getattr(self._data_source, "load_raster_index", None)
        self._raster_pages.batch_reader = getattr(self._data_source, "iter_raster_pages", None)
        if self._thumbnail_store is not None and self._thumbnail_store.capabilities & StoreCapability.MULTIPROCESS:
            self._raster_pages.cache = self._thumbnail_cache
        self._raster_pages.target(reader, self._visible_matrix_bounds(self._zoom_destination),
                                  self.matrix_width, self.matrix_height,
                                  (0, 0) if self._zoom_destination is not None else self._scroll_direction)
        if self._raster_pages.active and not self._result_poll_timer.isActive():
            self._result_poll_timer.start()
        if self._raster_pages.windows and not self._raster_pages.window_visible.isdisjoint(
            set().union(*self._raster_pages.windows.values())
        ):
            now = monotonic()
            if self._metadata_wait_started is None:
                self._metadata_wait_started = now
            if now - self._metadata_wait_started < 1.5:
                self._viewport_request_timer.start(20)
                return
        self._metadata_wait_started = None
        if self._viewport_future is not None and self._viewport_cancellation.cancelled:
            self._viewport_future.cancel()
            self._viewport_future = None
            self._viewport_future_signature = None
        if signature == self._viewport_future_signature:
            self._viewport_request_deferred = False
            return
        if self._viewport_future is not None:
            self._viewport_request_deferred = signature != self._last_applied_signature
            return
        if signature == self._last_applied_signature:
            return
        self._viewport_request_deferred = False
        self._viewport_future_signature = signature
        if self._raster_pages.windows and self._raster_pages.window_supported:
            request = replace(request, raster_window_pending=True)
        if request.single_frame_tiles and request.bounds.frame_count <= 256 and (self._raster_pages.pages or self._raster_pages.window_cells):
            digests = tuple(
                digest
                for x, y in request.bounds.coordinates()
                if (digest := self._raster_pages.digest(x, y)) is not None
            )
            request = replace(request, resident_preview_digests=digests)
        if self._thumbnail_batch_profile is None:
            self._thumbnail_batch_profile = profiling.begin_thumbnail_batch()
        batch = self._thumbnail_batch_profile
        source = self._data_source
        cancellation = CancellationFlag()
        self._viewport_cancellation = cancellation
        if batch is None:
            self._viewport_future = self._viewport_executor.submit(source.load_viewport, request, cancellation)
        else:

            def load_viewport():
                return source.load_viewport(request, cancellation)

            self._viewport_future = self._viewport_executor.submit(batch.profile_call, load_viewport)
        self._set_loading(True)
        if not self._result_poll_timer.isActive():
            self._result_poll_timer.start()
