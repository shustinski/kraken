"""qt: apply viewport result."""

from __future__ import annotations
from dataclasses import replace
from time import perf_counter
from PyQt6.QtGui import QPixmap
from kraken_core.frame_matrix.models import MatrixAssetRef, MatrixViewportResult
from kraken_core.frame_matrix.mosaic import MOSAIC_EDGE
from kraken_core.frame_matrix.prepared_tiles import TILE_FORMAT
from kraken_core.frame_matrix.storage import ThumbnailKey
from kraken_core.frame_matrix.transport import RASTER_PAGE_CELLS

from kraken_core.frame_matrix.qt_parts.viewport_tile_item import FrameCellData


class ApplyViewportResultMixin:
    def _apply_viewport_result(self, result: MatrixViewportResult) -> None:
        self._raster_pages.verified_bounds = result.request.bounds if result.request.lod == 0 else None
        previous_cells = self._cells
        previous_keys = self._cell_thumbnail_keys
        previous_futures = self._asset_futures
        keys: dict[tuple[int, int], ThumbnailKey] = {}
        cells: list[FrameCellData] = []
        for item in result.items:
            coordinate = (item.x, item.y)
            key = None
            thumbnail = None
            if item.asset is not None:
                key = ThumbnailKey(
                    source_key=item.asset.source_key,
                    source_revision=item.asset.source_revision,
                    lod=result.request.lod,
                    width=result.request.asset_width,
                    height=result.request.asset_height,
                    codec="png",
                )
                keys[coordinate] = key
                previous = previous_cells.get(coordinate)
                if previous is not None and previous_keys.get(coordinate) == key:
                    thumbnail = previous.thumbnail
                if thumbnail is None:
                    thumbnail = self._cached_thumbnail(key)
            cells.append(
                FrameCellData(
                    item.x,
                    item.y,
                    status=item.status,
                    performer_color=str(item.metadata.get("performer_color") or "") or None,
                    performer_initials=str(item.metadata.get("performer_initials") or ""),
                    datasets=tuple(item.metadata.get("datasets") or ()),
                    label=item.label,
                    tooltip=item.tooltip,
                    thumbnail=thumbnail,
                    payload={
                        "key": item.key,
                        "request_lod": result.request.lod,
                        **dict(item.metadata),
                    },
                )
            )
        self._pending_assets.clear()
        self._asset_futures = {}
        self._cell_thumbnail_keys = keys
        self.set_cells(cells)
        self.set_aggregates(result.aggregates)
        if self._mosaic_loader() is not None:
            if result.detail_tiles and self._mosaic_tile_cells() == 1:
                from kraken_core.frame_matrix.qt_parts.poll_background_results import _trim_fine_mosaics

                changed = set()
                for (x, y), payload in result.detail_tiles.items():
                    digest = self._raster_pages.digest(x, y)
                    cell = self._cells.get((x, y))
                    if digest and cell is not None and digest == cell.payload.get("asset_sha256"):
                        continue
                    key = (x - 1, self._row_for_y(y), 1, result.source_revision or "0", self.orientation().value)
                    image = None
                    if (x, y) in result.reused_detail_tiles and keys.get((x, y)) == previous_keys.get((x, y)):
                        previous_key = (key[0], key[1], 1, self._mosaic_revision, key[4])
                        image = self._mosaic_images.get(previous_key)
                    if image is None:
                        image = QPixmap()
                        if not image.loadFromData(payload):
                            continue
                    self._mosaic_images.pop(key, None)
                    self._mosaic_images[key] = image
                    changed.add(key[:3])
                _trim_fine_mosaics(self._mosaic_images, self.BASE_TILE_CELLS)
                if changed:
                    self._invalidate_mosaic_tiles(changed)
            self._request_mosaics(result)
            return
        if self._thumbnail_cache is None or self._asset_source is None:
            return
        batch = self._thumbnail_batch_profile
        retained: set[tuple[int, int]] = set()
        for item in result.items:
            coordinate = (item.x, item.y)
            key = keys.get(coordinate)
            if key is None or self._cells[coordinate].thumbnail is not None:
                continue
            prior = previous_futures.get(coordinate)
            previous = previous_cells.get(coordinate)
            if (
                prior is not None
                and prior[0] == self._viewport_generation
                and previous is not None
                and previous_keys.get(coordinate) == key
            ):
                future = prior[1]
                retained.add(coordinate)
                self._asset_futures[coordinate] = (self._viewport_generation, future)
            else:
                self._pending_assets.append((coordinate, key, item.asset))
        if batch is not None:
            self._thumbnail_batch_superseded += len(previous_futures) - len(retained)
        self._submit_pending_assets()

    def _resident_thumbnail(self, reference: MatrixAssetRef, key: ThumbnailKey) -> QPixmap | None:
        """Already available local pixels, when the host can supply a cheap GUI-thread preview."""
        return None

    def _submit_pending_assets(self, deadline: float | None = None) -> None:
        source = self._asset_source
        batch = self._thumbnail_batch_profile
        completed = []
        if deadline is None:
            deadline = perf_counter() + self._MAX_GUI_POLL_MS / 1000
        while (
            self._pending_assets and len(self._asset_futures) < self._MAX_ASSETS_IN_FLIGHT and perf_counter() < deadline
        ):
            coordinate, key, reference = self._pending_assets.popleft()

            pixmap = self._resident_thumbnail(reference, key)
            if pixmap is not None:
                self._remember_thumbnail(key, pixmap)
                completed.append(replace(self._cells[coordinate], thumbnail=pixmap))
                continue

            def produce(reference=reference, key=key):
                def load():
                    return source.load_asset(reference, width=key.width, height=key.height, cancellation=None)

                return batch.profile_call(load) if batch is not None else load()

            future = self._thumbnail_cache.request(
                key,
                produce,
                priority=0 if self.selection().contains(*coordinate) else 10,
            )
            self._asset_futures[coordinate] = (self._viewport_generation, future)
            if batch is not None:
                self._thumbnail_batch_total += 1
                batch.track(future)

        if completed:
            self.update_cells(completed)
            if batch is not None:
                self._thumbnail_batch_total += len(completed)
                self._thumbnail_batch_completed += len(completed)

    def _set_loading(self, loading: bool) -> None:
        normalized = bool(loading)
        if normalized == self._loading:
            return
        self._loading = normalized
        self.loadingChanged.emit(normalized)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._stop_zoom_animation(rebuild=False)
        if self._viewport_cancellation is not None:
            self._viewport_cancellation.cancel()
        if self._thumbnail_batch_profile is not None:
            self._thumbnail_batch_profile.cancel()
            self._thumbnail_batch_profile = None
        self._viewport_generation += 1
        self._viewport_request_timer.stop()
        self._result_poll_timer.stop()
        self._background_resources.close()
        self._thumbnail_cache = None
        self._pending_assets.clear()
        self._asset_futures.clear()
        self._viewport_future = None
        self._mosaic_futures.clear()
        self._mosaic_images.clear()
        super().closeEvent(event)

    def _mosaic_loader(self):
        for candidate in (self._data_source, self._asset_source):
            method = getattr(candidate, "load_mosaic", None)
            if callable(method):
                return method
        return None

    def _request_mosaics(self, result: MatrixViewportResult) -> bool:
        load_mosaic = self._mosaic_loader()
        if load_mosaic is None or self._thumbnail_cache is None:
            return False
        cells = self._mosaic_tile_cells()
        wanted: set[tuple[int, int]] = set()
        raster = self._raster_pages
        use_window = (raster.window_supported and not raster.disabled and bool(raster.window_visible)
                      and raster.window_reader is not None)
        self._deferred_mosaic_result = None
        for item in result.items:
            if item.asset is None:
                continue
            if cells == 1 or use_window:
                if use_window and (item.x, item.y) not in raster.window_visible:
                    continue
                digest = raster.digest(item.x, item.y)
                if digest and digest == item.metadata.get("asset_sha256"):
                    continue
                if (use_window and digest is None and (item.x, item.y) not in raster.window_cells
                        and ((item.x - 1) // RASTER_PAGE_CELLS, (item.y - 1) // RASTER_PAGE_CELLS) not in raster.pages):
                    # The raster scheduler owns this visible point, including
                    # when it is waiting behind an earlier camera position.
                    self._deferred_mosaic_result = result
                    continue
            wanted.add(((item.x - 1) // cells, self._row_for_y(item.y) // cells))
        for aggregate in result.aggregates:
            if not aggregate.materialized_count:
                continue
            bounds = aggregate.bounds
            first, last = sorted((self._row_for_y(bounds.y1), self._row_for_y(bounds.y2)))
            for tile_y in range(first // cells, last // cells + 1):
                for tile_x in range((bounds.x1 - 1) // cells, (bounds.x2 - 1) // cells + 1):
                    wanted.add((tile_x, tile_y))
        return self._request_mosaic_tiles(wanted, cells, result.source_revision or "0", load_mosaic)

    def _request_mosaic_tiles(self, wanted, cells, revision, load_mosaic) -> bool:
        orientation = self.orientation().value
        if revision != self._mosaic_revision:
            self._mosaic_revision = revision
            self._invalidate_tiles()
        self._mosaic_requested_cells = cells
        self._mosaic_requested = {(tile_x, tile_y, cells, revision, orientation) for tile_x, tile_y in wanted}
        previous = self._mosaic_futures
        self._mosaic_futures = {}
        kept = 0
        batch = self._thumbnail_batch_profile
        for tile_x, tile_y in wanted:
            kept += self._enqueue_mosaic(
                tile_x,
                tile_y,
                cells,
                revision,
                orientation,
                load_mosaic,
                previous,
                batch,
                priority=10,
            )
        overview = self._overview_tile_cells()
        # Resident raster pages can satisfy every visible frame, leaving no
        # viewport mosaics to fetch. The minimap still needs its layer overview.
        covers_matrix = bool(wanted) and cells >= max(self.matrix_width, self.matrix_height)
        if not covers_matrix and (0, 0, overview, revision, orientation) not in self._mosaic_futures:
            kept += self._enqueue_mosaic(
                0,
                0,
                overview,
                revision,
                orientation,
                load_mosaic,
                previous,
                batch,
                priority=1,
            )
        retained_futures = {future for _, future in self._mosaic_futures.values()}
        for _, future in previous.values():
            if future not in retained_futures:
                future.cancel()
        if batch is not None:
            self._thumbnail_batch_superseded += len(previous) - kept
        return True

    def _overview_tile_cells(self) -> int:
        span = max(self.matrix_width, self.matrix_height, 1)
        cells = self.BASE_TILE_CELLS
        while cells < span:
            cells *= 2
        return cells

    def _enqueue_mosaic(
        self,
        tile_x: int,
        tile_y: int,
        cells: int,
        revision: str,
        orientation: str,
        load_mosaic,
        previous: dict,
        batch,
        priority: int,
    ) -> int:
        key = (tile_x, tile_y, cells, revision, orientation)
        if key in self._mosaic_images:
            return 0
        x1 = tile_x * cells + 1
        x2 = min(self.matrix_width, x1 + cells - 1)
        row1 = tile_y * cells
        row2 = min(self.matrix_height - 1, row1 + cells - 1)
        y_top = self._y_for_row(row1)
        y_bottom = self._y_for_row(row2)
        y1, y2 = min(y_top, y_bottom), max(y_top, y_bottom)
        prior = previous.get(key)
        if prior is not None and prior[0] == self._viewport_generation:
            self._mosaic_futures[key] = prior
            return 1
        cache_key = ThumbnailKey(
            source_key=f"mosaic:v{TILE_FORMAT}:{x1}:{y1}:{x2}:{y2}:{orientation}",
            source_revision=revision,
            lod=cells,
            width=MOSAIC_EDGE,
            height=MOSAIC_EDGE,
            codec="png",
        )

        def produce(x1=x1, y1=y1, x2=x2, y2=y2, orientation=orientation, load_mosaic=load_mosaic):
            def load():
                return load_mosaic(x1=x1, y1=y1, x2=x2, y2=y2, orientation=orientation)

            return batch.profile_call(load) if batch is not None else load()

        future = self._thumbnail_cache.request(
            cache_key,
            produce,
            priority=priority,
            generation=self._thumbnail_cache.generation,
        )
        if batch is not None:
            self._thumbnail_batch_total += 1
            batch.track(future)
        self._mosaic_futures[key] = (self._viewport_generation, future)
        return 0
