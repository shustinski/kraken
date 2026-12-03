"""qt: update visible tiles."""
from __future__ import annotations
from typing import TYPE_CHECKING
import math
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter

from kraken_core.frame_matrix.mosaic import MOSAIC_DISPLAY_EDGE
from kraken_core.frame_matrix.qt_parts.module_state import (
    GridOrientation,
)

from kraken_core.frame_matrix.qt_parts.frame_rect import FrameRect

from kraken_core.frame_matrix.qt_parts.matrix_lod import MatrixLod

from kraken_core.frame_matrix.qt_parts.viewport_tile_item import (
    FrameSelection,
    _ViewportTileItem,
)


class UpdateVisibleTilesMixin:
    def center_on_frame(self, x: int, y: int) -> None:
        self.centerOn(self.scene_rect_for_frame(x, y).center())
        self._schedule_visible_update()

    def zoom_factor(self) -> float:
        return abs(float(self.transform().m11()))

    def _fitted_zoom_factor(self) -> float:
        """Largest scale at which the whole layer still covers the viewport."""

        scene_rect = self.sceneRect()
        viewport = self.viewport().rect()
        if (
            scene_rect.width() <= 0
            or scene_rect.height() <= 0
            or viewport.width() <= 0
            or viewport.height() <= 0
        ):
            return self.MIN_ZOOM
        width = viewport.width()
        height = viewport.height()
        vertical_bar = self.verticalScrollBar()
        horizontal_bar = self.horizontalScrollBar()
        if vertical_bar.isVisible():
            width += vertical_bar.width()
        if horizontal_bar.isVisible():
            height += horizontal_bar.height()
        fitted = min(width / scene_rect.width(), height / scene_rect.height())
        return max(self.MIN_ZOOM, min(self.MAX_ZOOM, fitted))

    def lod_level(self) -> MatrixLod:
        zoom = self.zoom_factor()
        if zoom < self.CELLS_LOD:
            return MatrixLod.OVERVIEW
        if zoom < self.DETAILS_LOD:
            return MatrixLod.CELLS
        return MatrixLod.DETAILS

    def reset_zoom(self) -> None:
        self._stop_zoom_animation(rebuild=False)
        self.resetTransform()
        self._after_transform()

    def set_zoom_factor(self, factor: float) -> None:
        self._stop_zoom_animation(rebuild=False)
        bounded = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(factor)))
        self.resetTransform()
        self.scale(bounded, bounded)
        self._after_transform()

    def zoom_to_fit(self) -> None:
        self._stop_zoom_animation(rebuild=False)
        scene_rect = self.sceneRect()
        if scene_rect.isEmpty():
            return
        self.fitInView(scene_rect, Qt.AspectRatioMode.KeepAspectRatio)
        if self.zoom_factor() < self.MIN_ZOOM:
            self.set_zoom_factor(self.MIN_ZOOM)
            return
        self._after_transform()

    def visible_item_count(self) -> int:
        return len(self._visible_tiles)

    def visible_tile_keys(self) -> tuple[tuple[int, int], ...]:
        return tuple(sorted(self._visible_tiles))

    def visible_scene_rect(self) -> QRectF:
        return self.mapToScene(self.viewport().rect()).boundingRect().intersected(self.sceneRect())

    def _ensure_inside(self, x: int, y: int) -> None:
        if not 1 <= int(x) <= self.matrix_width or not 1 <= int(y) <= self.matrix_height:
            raise ValueError(
                f"frame coordinate ({x}, {y}) is outside {self.matrix_width} x {self.matrix_height} matrix"
            )

    def _row_for_y(self, y: int) -> int:
        if self._orientation is GridOrientation.Y_DOWN:
            return y - 1
        return self.matrix_height - y

    def _y_for_row(self, row: int) -> int:
        if self._orientation is GridOrientation.Y_DOWN:
            return row + 1
        return self.matrix_height - row

    def _clamp_selection(self, selection: FrameSelection) -> FrameSelection:
        rectangles: list[FrameRect] = []
        for rectangle in selection.rectangles:
            if rectangle.x1 > self.matrix_width or rectangle.y1 > self.matrix_height:
                continue
            rectangles.append(
                FrameRect(
                    rectangle.x1,
                    rectangle.y1,
                    min(rectangle.x2, self.matrix_width),
                    min(rectangle.y2, self.matrix_height),
                )
            )
        return FrameSelection(tuple(rectangles))

    def _effective_tile_cells(self, zoom: float | None = None) -> int:
        zoom = max(self.MIN_ZOOM, self.zoom_factor() if zoom is None else zoom)
        required = max(self.BASE_TILE_CELLS, math.ceil(self.TILE_DEVICE_TARGET / (min(self._pitch_x, self._pitch_y) * zoom)))
        return 1 << (required - 1).bit_length()

    def _mosaic_tile_cells(self, zoom: float | None = None) -> int:
        """Select tile coverage from the displayed cell size.

        Graphics tiles never drop below ``BASE_TILE_CELLS``, but at close zoom a
        16-cell mosaic gives every frame only a few pixels. Finer mosaics cover
        the same graphics tile in pieces, so the image stays sharp.
        """

        zoom = self.zoom_factor() if zoom is None else zoom
        view_cells = self._effective_tile_cells(zoom)
        try:
            ratio = float(self.viewport().devicePixelRatioF())
        except (AttributeError, RuntimeError):
            ratio = 1.0
        device_cell = min(self._pitch_x, self._pitch_y) * max(self.MIN_ZOOM, zoom) * max(ratio, 1.0)
        fit = MOSAIC_DISPLAY_EDGE / max(device_cell, 1.0e-9)
        cells = self.FINEST_MOSAIC_CELLS
        while cells * 2 <= fit and cells * 2 <= view_cells:
            cells *= 2
        return min(view_cells, cells)

    def _rebuild_tile_index(self, tile_cells: int) -> None:
        buckets: dict[tuple[int, int], list[FrameCellData]] = {}
        for cell in self._cells.values():
            column = cell.x - 1
            row = self._row_for_y(cell.y)
            buckets.setdefault((column // tile_cells, row // tile_cells), []).append(cell)
        self._tile_index = {key: tuple(value) for key, value in buckets.items()}
        self._indexed_tile_cells = tile_cells

    def _schedule_visible_update(self, *_args: object) -> None:
        if self._update_scheduled:
            return
        self._update_scheduled = True
        QTimer.singleShot(0, self._run_scheduled_update)

    def _run_scheduled_update(self) -> None:
        self._update_scheduled = False
        if getattr(self, "_zoom_animating", False) and not self._has_zoom_rasters():
            return
        self._update_visible_tiles()

    def _update_visible_tiles(self) -> None:
        if self.viewport().width() <= 0 or self.viewport().height() <= 0:
            return
        tile_cells = self._effective_tile_cells()
        # Small graphics items at cell LOD bound the cost of a newly exposed
        # strip. HTTP mosaic coverage remains independent of this subdivision.
        if self._cells and getattr(self, "_data_source", None) is None:
            # Keep the same local buckets through the usual LOD transitions.
            # A wide overview still groups cells to bound the scene item count.
            tile_cells = max(self.BASE_TILE_CELLS, tile_cells // 2)
        elif tile_cells == self.BASE_TILE_CELLS and self.lod_level() is not MatrixLod.OVERVIEW:
            tile_cells //= 2
        if tile_cells != self._indexed_tile_cells:
            self._rebuild_tile_index(tile_cells)
            self._clear_tiles()

        visible = self.visible_scene_rect()
        if visible.isEmpty():
            return
        span_x = tile_cells * self._pitch_x
        span_y = tile_cells * self._pitch_y
        max_tile_x = (self.matrix_width - 1) // tile_cells
        max_tile_y = (self.matrix_height - 1) // tile_cells
        first_x = max(0, int(math.floor(visible.left() / span_x)) - 1)
        last_x = min(max_tile_x, int(math.floor(visible.right() / span_x)) + 1)
        first_y = max(0, int(math.floor(visible.top() / span_y)) - 1)
        last_y = min(max_tile_y, int(math.floor(visible.bottom() / span_y)) + 1)
        desired = {
            (tile_x, tile_y)
            for tile_y in range(first_y, last_y + 1)
            for tile_x in range(first_x, last_x + 1)
        }
        for key in tuple(self._visible_tiles):
            if key in desired:
                continue
            item = self._visible_tiles.pop(key)
            item.release_surfaces()
            self._graphics_scene.removeItem(item)
        for key in desired - self._visible_tiles.keys():
            item = _ViewportTileItem(self, key[0], key[1], tile_cells)
            self._visible_tiles[key] = item
            self._graphics_scene.addItem(item)

        lod = self.lod_level()
        pages = getattr(self, "_raster_pages", None)
        self._expand_visible_rasters = bool(pages and pages.pages and self._visible_matrix_bounds().frame_count <= 1024)
        density = self.zoom_factor() * self.viewport().devicePixelRatioF()
        for item in self._visible_tiles.values():
            item.configure_cache(self, density, lod)
        if lod is not self._last_lod:
            self._last_lod = lod
            self.lodChanged.emit(lod.value)
        self.viewportChanged.emit(visible)

    def _clear_tiles(self) -> None:
        for item in self._visible_tiles.values():
            item.release_surfaces()
            self._graphics_scene.removeItem(item)
        self._visible_tiles.clear()

    def _invalidate_tiles(self, *, metadata_only=False) -> None:
        if self._indexed_tile_cells == 0:
            self._update_visible_tiles()
        density = self.zoom_factor() * self.viewport().devicePixelRatioF()
        lod = self.lod_level()
        for item in self._visible_tiles.values():
            changed = item.configure_cache(self, density, lod)
            if changed or not metadata_only:
                item.update()
            item._grid.update()
        overlay = getattr(self, "_selection_overlay", None)
        if overlay is not None:
            overlay.update()
        self.viewport().update()
        for child in self.viewport().children():
            if child.objectName() == "matrixMinimap":
                child.invalidate_content()

    def _status_color(self, status: str) -> QColor:
        candidate = QColor(self._status_colors.get(status, self._status_colors["empty"]))
        return candidate if candidate.isValid() else QColor("#1f2937")

    def _invalidate_mosaic_tiles(self, changed):
        size = self._indexed_tile_cells
        if not size:
            self._invalidate_tiles()
            return
        dirty = set()
        for x, y, span in changed:
            if span <= size:
                dirty.add((x * span // size, y * span // size))
            else:
                dirty.update(
                    (col, row)
                    for col, row in self._visible_tiles
                    if col * size // span == x and row * size // span == y
                )
        for key in dirty:
            if (item := self._visible_tiles.get(key)) is not None:
                item.update()
        for child in self.viewport().children():
            if child.objectName() == "matrixMinimap":
                child.invalidate_content()

    def _paint_overview_tile(self, painter: QPainter, tile: _ViewportTileItem) -> None:
        """Far zoom shows the continuous layer image, not one status block per tile."""

        if self._paint_loaded_mosaic(painter, tile):
            return
        painter.fillRect(tile.boundingRect(), self._status_color("empty"))
        if self._fill_mode == "thumbnail":
            sheet = self._local_photo_sheet(painter, tile)
            if sheet is not None:
                painter.drawPixmap(tile.boundingRect(), sheet, QRectF(sheet.rect()))
                return
            for cell in self._tile_index.get((tile.tile_x, tile.tile_y), ()):
                if cell.thumbnail is not None:
                    rect = self._cell_rect(cell.x - 1, self._row_for_y(cell.y))
                    painter.drawPixmap(rect, cell.thumbnail, QRectF(cell.thumbnail.rect()))

if TYPE_CHECKING:
    from kraken_core.frame_matrix.qt_parts.viewport_tile_item import FrameCellData
