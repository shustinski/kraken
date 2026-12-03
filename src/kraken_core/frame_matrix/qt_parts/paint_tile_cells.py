"""qt: paint tile cells."""

from __future__ import annotations
from typing import TYPE_CHECKING
from collections.abc import Mapping
import math
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap
from kraken_core.frame_matrix.models import (
    MatrixItem,
)

from kraken_core.frame_matrix.qt_parts.module_state import _LOGGER

from kraken_core.frame_matrix.qt_parts.matrix_lod import MatrixLod

from kraken_core.frame_matrix.qt_parts.viewport_tile_item import FrameCellData


class PaintTileCellsMixin:
    def _paint_tile_cells(self, painter: QPainter, tile: _ViewportTileItem, lod: MatrixLod, exposed: QRectF) -> None:
        pitch_x, pitch_y = self._pitch_x, self._pitch_y
        # With overlap a cell reaches past its step, so look one step back.
        reach_x = max(0.0, self._cell_w - pitch_x)
        reach_y = max(0.0, self._cell_h - pitch_y)
        start_column = max(tile.tile_x * tile.tile_cells, int(math.floor((exposed.left() - reach_x) / pitch_x)))
        start_row = max(tile.tile_y * tile.tile_cells, int(math.floor((exposed.top() - reach_y) / pitch_y)))
        end_column = min(
            self.matrix_width, (tile.tile_x + 1) * tile.tile_cells, int(math.ceil(exposed.right() / pitch_x))
        )
        end_row = min(
            self.matrix_height, (tile.tile_y + 1) * tile.tile_cells, int(math.ceil(exposed.bottom() / pitch_y))
        )
        from kraken_core.theme import scene_color

        base_pen = QPen(QColor("#475569"), 1.0)
        base_pen.setCosmetic(True)
        cell_border_width = 3.0
        selection_color = QColor(scene_color("selection"))
        selection_fill = QColor(selection_color)
        selection_fill.setAlphaF(0.2)
        plain = getattr(tile, "separate_grid", False)
        raster_pages = getattr(self, "_raster_pages", None)
        if raster_pages is not None and not (raster_pages.pages or raster_pages.window_cells):
            raster_pages = None
        expand_pages = raster_pages is not None and self._visible_matrix_bounds().frame_count <= 1024
        zoom_piece = None if plain else self._zoom_raster_piece(exposed.intersected(tile.boundingRect()))
        raster_images = {}
        fill_rows = () if zoom_piece is not None and self._zoom_raster[2] else range(start_row, end_row)
        if plain and fill_rows:
            painter.fillRect(exposed.intersected(tile.boundingRect()), self._empty_fill)
        for row in fill_rows:
            y = self._y_for_row(row)
            for column in range(start_column, end_column):
                x = column + 1
                prepared = self._prepared_by_cell.get((x, y))
                if not plain or (prepared is not None and prepared.fill != self._empty_fill):
                    painter.fillRect(self._cell_rect(column, row), self._empty_fill if prepared is None else prepared.fill)
                if raster_pages is not None and zoom_piece is None:
                    raster = raster_pages.image(x, y, expand=expand_pages)
                    if raster is not None:
                        checked = raster_pages.verified_bounds
                        cell = self._cells.get((x, y))
                        payload = cell.payload if cell and isinstance(cell.payload, Mapping) else {}
                        if checked is None or not checked.contains(x, y) or payload.get("asset_sha256") == raster[0]:
                            raster_images[x, y] = raster[1]
        count = (end_column - start_column) * (end_row - start_row)
        complete = zoom_piece is not None or len(raster_images) == count
        tile.covered_by_raster = complete and zoom_piece is None and exposed.contains(tile.boundingRect())
        backdrop = not complete and self._paint_loaded_mosaic(painter, tile)
        mosaic = complete or backdrop
        if zoom_piece is not None:
            painter.drawPixmap(*zoom_piece)
        for (x, y), image in raster_images.items():
            rect = self._cell_rect(x - 1, self._row_for_y(y))
            if backdrop and image.hasAlphaChannel():
                prepared = self._prepared_by_cell.get((x, y))
                painter.fillRect(rect, self._empty_fill if prepared is None else prepared.fill)
            painter.drawImage(rect, raster_pages.display_image(image))
        label_color = QColor(scene_color("label"))
        if plain:
            self._paint_plain_cells(
                painter,
                tile,
                lod,
                mosaic,
                raster_images,
                start_column,
                end_column,
                start_row,
                end_row,
                selection_fill,
                label_color,
            )
            return
        renderers = getattr(self, "_renderers", ())
        required = [type(renderer).__dict__.get("metadata_keys") for renderer in renderers]
        overlay_keys = None if None in required else frozenset().union(*required)
        semantic = None
        for row in range(start_row, end_row):
            y = self._y_for_row(row)
            for column in range(start_column, end_column):
                x = column + 1
                cell = self._cells.get((x, y)) or FrameCellData(x, y)
                payload = cell.payload if isinstance(cell.payload, Mapping) else {}
                rect = self._cell_rect(column, row)
                if (
                    not mosaic
                    and (x, y) not in raster_images
                    and self._fill_mode == "thumbnail"
                    and lod in {MatrixLod.CELLS, MatrixLod.DETAILS}
                    and cell.thumbnail is not None
                    and not cell.thumbnail.isNull()
                ):
                    painter.save()
                    painter.setOpacity(0.92)
                    painter.drawPixmap(rect.toRect(), cell.thumbnail)
                    painter.restore()

                selected = (x, y) in self._selected_coordinates
                if selected:
                    painter.fillRect(rect, selection_fill)
                if self._border_mode != "none":
                    prepared = self._prepared_by_cell.get((x, y))
                    border_color = self._empty_border if prepared is None else prepared.border
                    semantic_pen = QPen(
                        border_color if border_color.isValid() else base_pen.color(),
                        cell_border_width,
                    )
                    semantic_pen.setCosmetic(True)
                    painter.setPen(semantic_pen)
                    painter.drawRect(rect)

                if lod is MatrixLod.DETAILS:
                    painter.setPen(label_color)
                    frame_number = (y - 1) * self.matrix_width + x
                    coordinate_text = cell.label or f"{frame_number:04d}"
                    painter.drawText(
                        rect.adjusted(4.0, 3.0, -4.0, -3.0),
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                        coordinate_text,
                    )
                    if cell.performer_initials:
                        painter.drawText(
                            rect.adjusted(4.0, 3.0, -4.0, -3.0),
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
                            cell.performer_initials,
                        )
                if renderers and (overlay_keys is None or not overlay_keys.isdisjoint(payload)):
                    if semantic is None:
                        semantic = self.semantic_lod().value if callable(getattr(self, "semantic_lod", None)) else lod.value
                    matrix_item = MatrixItem(
                        key=str(payload.get("key") or f"{x}:{y}"),
                        x=x,
                        y=y,
                        status=cell.status,
                        label=cell.label,
                        tooltip=cell.tooltip,
                        metadata=dict(payload),
                    )
                    context = {
                        "painter": painter,
                        "rect": rect,
                        "lod": lod.value,
                        "selected": selected,
                        "semantic_lod": semantic,
                    }
                    for renderer in renderers:
                        try:
                            renderer.render(matrix_item, context)
                        except Exception:
                            _LOGGER.exception(
                                "Matrix renderer %r failed for cell (%s, %s)",
                                renderer,
                                x,
                                y,
                            )
                            continue

    def _local_photo_sheet(self, painter: QPainter, tile: _ViewportTileItem) -> QPixmap | None:
        """Reuse local photos across nearby scales, independently of labels and borders."""
        if (
            getattr(self, "_data_source", None) is not None
            or not self._cells
            or self.cell_size() != self.cell_pitch()
            or tile.tile_cells > self.BASE_TILE_CELLS
        ):
            return None
        cells = self._tile_index.get((tile.tile_x, tile.tile_y), ())
        if not cells:
            return None
        density = abs(painter.deviceTransform().m11())
        if density > 0.75:
            return None
        density = math.ceil(density * 4) / 4
        bounds = tile.boundingRect()
        width = math.ceil(bounds.width() * density)
        height = math.ceil(bounds.height() * density)
        if width * height > 1024**2:
            return None
        key = (
            tile.tile_x,
            tile.tile_y,
            tile.tile_cells,
            self.orientation(),
            self.matrix_size(),
            self.cell_pitch(),
            width,
            height,
        )
        sheet = self._local_photo_tiles.get(key)
        if sheet is None:
            sheet = QPixmap(width, height)
            sheet.fill(Qt.GlobalColor.transparent)
            target = QPainter(sheet)
            target.setRenderHints(self._steady_render_hints)
            target.scale(width / bounds.width(), height / bounds.height())
            target.translate(-bounds.topLeft())
            for cell in cells:
                if cell.thumbnail is not None:
                    rect = self._cell_rect(cell.x - 1, self._row_for_y(cell.y))
                    target.drawPixmap(rect, cell.thumbnail, QRectF(cell.thumbnail.rect()))
            target.end()
            self._local_photo_tiles[key] = sheet
            self._local_photo_bytes += width * height * 4
            while self._local_photo_bytes > 160 * 1024**2:
                _, removed = self._local_photo_tiles.popitem(last=False)
                self._local_photo_bytes -= removed.width() * removed.height() * 4
        else:
            self._local_photo_tiles.move_to_end(key)
        return sheet

    def _paint_plain_cells(self, painter, tile, lod, mosaic, rasters, left, right, top, bottom, selection, label_color):
        # This tile has a contiguous grid and no custom overlays. Only occupied
        # cells can supply local thumbnails; default labels need no cell model.
        if not mosaic and self._fill_mode == "thumbnail":
            painter.save()
            painter.setOpacity(0.92)
            sheet = None if rasters else self._local_photo_sheet(painter, tile)
            if sheet is not None:
                painter.drawPixmap(tile.boundingRect(), sheet, QRectF(sheet.rect()))
            else:
                for cell in self._tile_index.get((tile.tile_x, tile.tile_y), ()):
                    if cell.thumbnail is not None and (cell.x, cell.y) not in rasters:
                        rect = self._cell_rect(cell.x - 1, self._row_for_y(cell.y))
                        painter.drawPixmap(rect.toRect(), cell.thumbnail)
            painter.restore()
        if lod is not MatrixLod.DETAILS and not self._selected_coordinates:
            return
        painter.setPen(label_color)
        align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        for row in range(top, bottom):
            y = self._y_for_row(row)
            for col in range(left, right):
                rect = self._cell_rect(col, row)
                point = col + 1, y
                if point in self._selected_coordinates:
                    painter.fillRect(rect, selection)
                if lod is MatrixLod.DETAILS:
                    cell = self._cells.get(point)
                    label = cell.label if cell and cell.label else f"{(y - 1) * self.matrix_width + col + 1:04d}"
                    box = rect.adjusted(4.0, 3.0, -4.0, -3.0)
                    painter.drawText(box, align, label)
                    if cell and cell.performer_initials:
                        painter.drawText(
                            box, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, cell.performer_initials
                        )

    def _paint_loaded_mosaic(self, painter: QPainter, tile: _ViewportTileItem) -> bool:
        """Draw the exact tile, or the previous level until that tile arrives."""

        pieces = self._mosaic_pieces(tile)
        if not pieces:
            return False
        for pixmap, source, dest in pieces:
            painter.drawPixmap(dest, pixmap, source)
        return True

    def _mosaic_pieces(self, tile: _ViewportTileItem) -> tuple[tuple[QPixmap, QRectF, QRectF], ...]:
        images = getattr(self, "_mosaic_images", None)
        revision = getattr(self, "_mosaic_revision", None)
        if not images or revision is None:
            return ()
        orientation = self.orientation().value
        wanted = self._mosaic_tile_cells() if callable(getattr(self, "_mosaic_tile_cells", None)) else tile.tile_cells
        if wanted < tile.tile_cells:
            sharp, complete = self._child_mosaic_pieces(tile, wanted, revision, orientation)
            if complete:
                return sharp
            return (*self._backdrop_mosaic_pieces(tile, revision, orientation), *sharp)
        return self._backdrop_mosaic_pieces(tile, revision, orientation)

    def _backdrop_mosaic_pieces(
        self,
        tile: _ViewportTileItem,
        revision: object,
        orientation: str,
    ) -> tuple[tuple[QPixmap, QRectF, QRectF], ...]:
        exact = self._stored_mosaic(tile.tile_x, tile.tile_y, tile.tile_cells, revision, orientation)
        if exact is not None:
            target = tile.boundingRect()
            return ((exact, QRectF(0, 0, exact.width(), exact.height()), target),)
        coarser = self._coarser_mosaic_piece(tile, revision, orientation)
        if coarser is not None:
            return (coarser,)
        return self._finer_mosaic_pieces(tile, revision, orientation)

    def _child_mosaic_pieces(
        self,
        tile: _ViewportTileItem,
        finer: int,
        revision: object,
        orientation: str,
    ) -> tuple[tuple[tuple[QPixmap, QRectF, QRectF], ...], bool]:
        """Pieces of one finer level over this tile, and whether none is still on its way."""

        target = tile.boundingRect()
        scale = tile.tile_cells // finer
        requested = getattr(self, "_mosaic_requested", set())
        # Until a request for this level went out, a missing child may still hold an image.
        children = {}
        for (x, y, span, version, direction), pixmap in self._mosaic_images.items():
            if span != finer or direction != orientation or x // scale != tile.tile_x or y // scale != tile.tile_y:
                continue
            if not pixmap.isNull() and (version == revision or (x, y) not in children):
                children[x, y] = pixmap
        complete = getattr(self, "_mosaic_requested_cells", None) == finer and all(
            (x, y) in children for x, y, span, version, direction in requested
            if span == finer and version == revision and direction == orientation
            and x // scale == tile.tile_x and y // scale == tile.tile_y
        )
        pieces = tuple(
            (pixmap, QRectF(pixmap.rect()), _child_destination(
                tile, x, y, finer, target, self.matrix_width, self.matrix_height
            ))
            for (x, y), pixmap in children.items()
        )
        return pieces, complete and bool(pieces)

    def _stored_mosaic(
        self,
        tile_x: int,
        tile_y: int,
        cells: int,
        revision: object,
        orientation: str,
    ) -> QPixmap | None:
        images = self._mosaic_images
        found = images.get((tile_x, tile_y, cells, revision, orientation))
        if found is not None and not found.isNull():
            return found
        for key, pixmap in images.items():
            if (
                len(key) >= 5
                and key[0] == tile_x
                and key[1] == tile_y
                and key[2] == cells
                and key[4] == orientation
                and pixmap is not None
                and not pixmap.isNull()
            ):
                return pixmap
        return None

    def _coarser_mosaic_piece(
        self,
        tile: _ViewportTileItem,
        revision: object,
        orientation: str,
    ) -> tuple[QPixmap, QRectF, QRectF] | None:
        cells = tile.tile_cells * 2
        limit = _covering_cell_count(self.matrix_width, self.matrix_height, cells)
        while cells <= limit:
            parent_x = (tile.tile_x * tile.tile_cells) // cells
            parent_y = (tile.tile_y * tile.tile_cells) // cells
            pixmap = self._stored_mosaic(parent_x, parent_y, cells, revision, orientation)
            if pixmap is not None:
                source = _source_in_parent(tile, cells, pixmap, self.matrix_width, self.matrix_height)
                return pixmap, source, tile.boundingRect()
            cells *= 2
        return None

    def _finer_mosaic_pieces(
        self,
        tile: _ViewportTileItem,
        revision: object,
        orientation: str,
    ) -> tuple[tuple[QPixmap, QRectF, QRectF], ...]:
        # At overview scale a graphics tile may cover millions of empty slots.
        # Only decoded descendants can contribute a fallback.
        level = 0
        candidates = {}
        for (x, y, cells, version, direction), pixmap in self._mosaic_images.items():
            if direction != orientation or not level <= cells < tile.tile_cells or pixmap.isNull():
                continue
            scale = tile.tile_cells // cells
            if x // scale != tile.tile_x or y // scale != tile.tile_y:
                continue
            if cells > level:
                candidates.clear()
                level = cells
            if version == revision or (x, y) not in candidates:
                candidates[x, y] = pixmap
        target = tile.boundingRect()
        return tuple(
            (
                pixmap,
                QRectF(pixmap.rect()),
                _child_destination(tile, x, y, level, target, self.matrix_width, self.matrix_height),
            )
            for (x, y), pixmap in candidates.items()
        )


def _covering_cell_count(width: int, height: int, minimum: int) -> int:
    """Smallest power-of-two cell span that covers the matrix and ``minimum``."""

    span = max(int(width), int(height), int(minimum), 1)
    cells = max(1, int(minimum))
    while cells < span:
        cells *= 2
    return cells


def _source_in_parent(
    tile: _ViewportTileItem,
    parent_cells: int,
    pixmap: QPixmap,
    matrix_width: int,
    matrix_height: int,
) -> QRectF:
    parent_x = (tile.tile_x * tile.tile_cells) // parent_cells
    parent_y = (tile.tile_y * tile.tile_cells) // parent_cells
    origin_column = parent_x * parent_cells
    origin_row = parent_y * parent_cells
    parent_columns = min(parent_cells, matrix_width - origin_column)
    parent_rows = min(parent_cells, matrix_height - origin_row)
    column = tile.tile_x * tile.tile_cells
    row = tile.tile_y * tile.tile_cells
    columns = min(tile.tile_cells, matrix_width - column)
    rows = min(tile.tile_cells, matrix_height - row)
    return QRectF(
        (column - origin_column) / parent_columns * pixmap.width(),
        (row - origin_row) / parent_rows * pixmap.height(),
        columns / parent_columns * pixmap.width(),
        rows / parent_rows * pixmap.height(),
    )


def _child_destination(
    tile: _ViewportTileItem,
    child_x: int,
    child_y: int,
    child_cells: int,
    target: QRectF,
    matrix_width: int,
    matrix_height: int,
) -> QRectF:
    origin_column = tile.tile_x * tile.tile_cells
    origin_row = tile.tile_y * tile.tile_cells
    columns = min(tile.tile_cells, matrix_width - origin_column)
    rows = min(tile.tile_cells, matrix_height - origin_row)
    column = child_x * child_cells
    row = child_y * child_cells
    child_columns = min(child_cells, matrix_width - column)
    child_rows = min(child_cells, matrix_height - row)
    return QRectF(
        target.left() + (column - origin_column) / columns * target.width(),
        target.top() + (row - origin_row) / rows * target.height(),
        child_columns / columns * target.width(),
        child_rows / rows * target.height(),
    )


if TYPE_CHECKING:
    from kraken_core.frame_matrix.qt_parts.viewport_tile_item import _ViewportTileItem
