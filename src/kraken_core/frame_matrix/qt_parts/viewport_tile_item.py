"""qt: viewport tile item."""

from __future__ import annotations
from typing import TYPE_CHECKING
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any
import math
import weakref
from PyQt6 import sip
from PyQt6.QtCore import QLineF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap, QPixmapCache
from PyQt6.QtWidgets import (
    QGraphicsItem,
    QStyleOptionGraphicsItem,
    QWidget,
)

from kraken_core.frame_matrix.qt_parts.frame_rect import FrameRect

from kraken_core.frame_matrix.qt_parts.matrix_lod import MatrixLod


@dataclass(frozen=True, slots=True)
class FrameSelection:
    """Compact selection represented by rectangles, not millions of IDs."""

    rectangles: tuple[FrameRect, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rectangles", tuple(self.rectangles))

    def disjoint_rectangles(self) -> tuple[FrameRect, ...]:
        if len(self.rectangles) <= 1:
            return self.rectangles
        result: list[FrameRect] = []
        for rect in self.rectangles:
            pieces = (rect,)
            for existing in result:
                pieces = tuple(part for piece in pieces for part in piece.excluding(existing))
                if not pieces:
                    break
            result.extend(pieces)
        return tuple(result)

    @classmethod
    def single(cls, x: int, y: int) -> FrameSelection:
        return cls((FrameRect(x, y, x, y),))

    @property
    def is_empty(self) -> bool:
        return not self.rectangles

    def contains(self, x: int, y: int) -> bool:
        return any(rectangle.contains(x, y) for rectangle in self.rectangles)

    def coordinates(self, *, maximum: int | None = None) -> Iterator[tuple[int, int]]:
        """Iterate unique coordinates, optionally protecting callers from expansion."""
        seen: set[tuple[int, int]] = set()
        for rectangle in self.rectangles:
            for coordinate in rectangle.coordinates():
                if coordinate in seen:
                    continue
                seen.add(coordinate)
                if maximum is not None and len(seen) > maximum:
                    raise ValueError(f"selection contains more than {maximum} frames")
                yield coordinate


@dataclass(frozen=True, slots=True)
class FrameCellData:
    """Presentation data for one materialized layer/frame state."""

    x: int
    y: int
    status: str = "empty"
    performer_color: str | None = None
    performer_initials: str = ""
    datasets: tuple[Mapping[str, object], ...] = field(default=(), compare=False, repr=False)
    label: str = ""
    tooltip: str = ""
    thumbnail: QPixmap | None = field(default=None, compare=False, repr=False)
    payload: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if int(self.x) < 1 or int(self.y) < 1:
            raise ValueError("frame coordinates are one-based and must be positive")
        object.__setattr__(self, "x", int(self.x))
        object.__setattr__(self, "y", int(self.y))
        object.__setattr__(self, "status", str(self.status or "empty"))


@dataclass(frozen=True, slots=True)
class FrameContext:
    """Value emitted for a frame context menu request."""

    x: int
    y: int
    cell: FrameCellData
    selection: FrameSelection


class _ViewportTileItem(QGraphicsItem):
    """One visible tile; it paints either an aggregate or its individual cells."""

    def __init__(self, owner: FrameMatrixView, tile_x: int, tile_y: int, tile_cells: int) -> None:
        super().__init__()
        self._owner = weakref.ref(owner)
        self.tile_x = tile_x
        self.tile_y = tile_y
        self.tile_cells = tile_cells
        pitch_x, pitch_y = owner.cell_pitch()
        left = tile_x * tile_cells * pitch_x
        top = tile_y * tile_cells * pitch_y
        columns = min(tile_cells, owner.matrix_width - tile_x * tile_cells)
        rows = min(tile_cells, owner.matrix_height - tile_y * tile_cells)
        width, height = owner._scene_extent(columns, rows)
        self._bounds = QRectF(left, top, width, height)
        self._surfaces = {}
        self._cache_policy = None
        self.covered_by_raster = False
        self._style_key = None
        self._cell_content = None
        self._local_fill = None
        self._grid = _TileBorders(self)
        self.separate_grid = False
        self._zoom_snapshot: QPixmap | None = None
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption, True)

    def _refresh_cell_content(self, owner: FrameMatrixView) -> bool:
        style = owner._visual_revision, tuple(getattr(owner, "_renderers", ()))
        if self._style_key == style:
            return False
        self._style_key = style
        layers = [type(renderer).__dict__.get("metadata_keys") for renderer in style[1]]
        keys = frozenset().union(*(layer for layer in layers if layer is not None))
        cells = owner._tile_index.get((self.tile_x, self.tile_y), ())
        self._plain = None not in layers and not (
            keys and any(isinstance(cell.payload, Mapping) and not keys.isdisjoint(cell.payload) for cell in cells)
        )
        self._local_fill = None
        if self._plain and getattr(owner, "_data_source", None) is None and self.tile_cells <= owner.BASE_TILE_CELLS:
            columns = min(self.tile_cells, owner.matrix_width - self.tile_x * self.tile_cells)
            rows = min(self.tile_cells, owner.matrix_height - self.tile_y * self.tile_cells)
            fill = owner._empty_fill
            if cells and len(cells) == columns * rows:
                fill = owner._prepared_by_cell[cells[0].x, cells[0].y].fill
            if all(owner._prepared_by_cell[c.x, c.y].fill == fill for c in cells):
                self._local_fill = fill
        if not self._plain or self.tile_cells > owner.BASE_TILE_CELLS or getattr(owner, "_data_source", None) is None:
            return True
        raster = getattr(owner, "_raster_pages", None)
        checked = raster.verified_bounds if raster else None
        clip = None
        if checked is not None:
            size = self.tile_cells
            first_y = owner._y_for_row(self.tile_y * size)
            last_y = owner._y_for_row(min(owner.matrix_height, (self.tile_y + 1) * size) - 1)
            x1, x2 = max(checked.x1, self.tile_x * size + 1), min(checked.x2, (self.tile_x + 1) * size)
            y1, y2 = max(checked.y1, min(first_y, last_y)), min(checked.y2, max(first_y, last_y))
            if x1 <= x2 and y1 <= y2:
                clip = x1, y1, x2, y2
        # Cosmetic borders are independent. A fresh metadata window can keep
        # the photographic surface if its labels, fills and verified pixels agree.
        content = (
            clip,
            owner._empty_fill.rgba(),
            tuple(
                (
                    c.x,
                    c.y,
                    c.label,
                    c.performer_initials,
                    c.thumbnail.cacheKey() if c.thumbnail else 0,
                    owner._prepared_by_cell[c.x, c.y].fill.rgba(),
                    c.payload.get("asset_sha256") if isinstance(c.payload, Mapping) else None,
                )
                for c in cells
            ),
        )
        changed = content != self._cell_content
        self._cell_content = content
        return changed

    def configure_cache(self, owner: FrameMatrixView, density: float, lod: MatrixLod) -> bool:
        changed = self._refresh_cell_content(owner)
        # Round up to 1, 1.5 or 2 device pixels per scene unit (and their
        # power-of-two multiples). The retained source never needs enlarging.
        scale = 2.0 ** math.ceil(math.log2(density))
        if density <= 0.75 * scale:
            scale *= 0.75
        longest = max(self._bounds.width(), self._bounds.height())
        overview = lod is MatrixLod.OVERVIEW or self.tile_cells > owner.BASE_TILE_CELLS
        regular = self._plain and owner.cell_pitch() == owner.cell_size()
        retained = (regular or overview) and longest * scale <= 1600
        if retained:
            span = None
            if getattr(owner, "_mosaic_images", None):
                span = (
                    self._cache_policy[3]
                    if self.covered_by_raster and self._cache_policy
                    else owner._mosaic_tile_cells()
                )
            policy = (QGraphicsItem.CacheMode.NoCache, scale, lod, span, owner._expand_visible_rasters)
        else:
            mode = (
                QGraphicsItem.CacheMode.NoCache
                if not self._plain or owner._zoom_animating or longest * density > 1800
                else QGraphicsItem.CacheMode.DeviceCoordinateCache
            )
            policy = (mode, 0, lod, None, False)
        if self._cache_policy != policy:
            self._cache_policy = policy
            self.separate_grid = retained and not overview
            self._grid.setVisible(self.separate_grid)
            self.setCacheMode(policy[0])
            super().update()
        return changed or not self.separate_grid

    def release_surfaces(self) -> None:
        self.covered_by_raster = False
        for key in self._surfaces.values():
            if key.isValid():
                QPixmapCache.remove(key)
        self._surfaces.clear()

    def update(self, *args):
        self.release_surfaces()
        super().update(*args)

    def _surface(self, owner: FrameMatrixView, lod: MatrixLod, painter: QPainter) -> QPixmap:
        font = painter.font().key() if lod is MatrixLod.DETAILS else None
        policy = (*self._cache_policy, font)
        key = self._surfaces.get(policy)
        if key is not None and (pixmap := QPixmapCache.find(key)) is not None:
            return pixmap
        bounds = self._bounds
        scale = policy[1]
        pixmap = QPixmap(max(1, math.ceil(bounds.width() * scale)), max(1, math.ceil(bounds.height() * scale)))
        pixmap.fill(Qt.GlobalColor.transparent)
        target = QPainter(pixmap)
        try:
            # Downsample the existing tile in one native blit when its imagery
            # and LOD match. Replaying thousands of thumbnails during zoom-out
            # otherwise stalls the GUI at each scale change.
            for previous, stored in self._surfaces.items():
                if previous[1] > scale and previous[2:] == policy[2:]:
                    source = QPixmapCache.find(stored)
                    if source is not None:
                        target.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                        target.drawPixmap(pixmap.rect(), source)
                        break
            else:
                source = None
            if source is None:
                self._paint_surface(owner, lod, painter, target, pixmap)
        finally:
            target.end()
        self._surfaces = {p: k for p, k in self._surfaces.items() if k.isValid()}
        self._surfaces[policy] = QPixmapCache.insert(pixmap)
        return pixmap

    def _paint_surface(
        self, owner: FrameMatrixView, lod: MatrixLod, painter: QPainter, target: QPainter, pixmap: QPixmap
    ) -> None:
        bounds = self._bounds
        target.setFont(painter.font())
        target.setRenderHints(owner._steady_render_hints)
        target.scale(pixmap.width() / bounds.width(), pixmap.height() / bounds.height())
        target.translate(-bounds.topLeft())
        if self.separate_grid:
            owner._paint_tile_cells(target, self, lod, bounds)
        else:
            owner._paint_overview_tile(target, self)

    def boundingRect(self) -> QRectF:  # type: ignore[override]
        return self._bounds

    def paint(  # type: ignore[override]
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        del widget
        owner = self._owner()
        if owner is None or sip.isdeleted(owner):
            return
        snapshot = self._zoom_snapshot
        if snapshot is not None and not snapshot.isNull() and owner._zoom_animating and not owner._capturing_zoom_frame:
            painter.drawPixmap(self._bounds, snapshot, QRectF(snapshot.rect()))
            return
        lod = owner.lod_level()
        if (
            lod is not MatrixLod.DETAILS
            and self._local_fill is not None
            and owner._fill_mode == "thumbnail"
            and not getattr(owner, "_mosaic_images", None)
            and (lod is MatrixLod.OVERVIEW or self.separate_grid)
        ):
            pages = getattr(owner, "_raster_pages", None)
            sheet = None if pages and (pages.pages or pages.window_cells) else owner._local_photo_sheet(painter, self)
            if sheet is not None:
                painter.save()
                painter.fillRect(
                    self._bounds, owner._status_color("empty") if lod is MatrixLod.OVERVIEW else self._local_fill
                )
                if lod is MatrixLod.CELLS:
                    painter.setOpacity(0.92)
                painter.drawPixmap(self._bounds, sheet, QRectF(sheet.rect()))
                painter.restore()
                return
        if self._cache_policy and self._cache_policy[1] and self._cache_policy[2] is lod:
            surface = self._surface(owner, lod, painter)
            painter.drawPixmap(self._bounds, surface, QRectF(surface.rect()))
        elif lod is MatrixLod.OVERVIEW or self.tile_cells > owner.BASE_TILE_CELLS:
            owner._paint_overview_tile(painter, self)
        else:
            owner._paint_tile_cells(painter, self, lod, option.exposedRect)


class _TileBorders(QGraphicsItem):
    """Device-width borders over a retained, regular image tile."""

    def __init__(self, tile):
        super().__init__(tile)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._revision = -1
        self._lines = []
        self._runs = []
        self.hide()

    def boundingRect(self):
        return self.parentItem().boundingRect()

    def paint(self, painter, option, widget=None):
        tile = self.parentItem()
        owner = tile._owner()
        if owner is None or owner._border_mode == "none":
            return
        if self._revision != owner._visual_revision:
            self._revision = owner._visual_revision
            self._prepare(owner, tile)
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for pen, rects in self._runs:
            painter.setPen(pen)
            if self._lines:
                painter.drawLines(self._lines)
            else:
                painter.drawRects(rects)
        painter.restore()

    def _prepare(self, owner, tile):
        size = tile.tile_cells
        columns = range(tile.tile_x * size, min(owner.matrix_width, (tile.tile_x + 1) * size))
        rows = range(tile.tile_y * size, min(owner.matrix_height, (tile.tile_y + 1) * size))
        self._runs = []
        self._lines = []
        cells = owner._tile_index.get((tile.tile_x, tile.tile_y), ())
        colors = {owner._prepared_by_cell[cell.x, cell.y].border.rgba() for cell in cells}
        if len(cells) < len(columns) * len(rows):
            colors.add(owner._empty_border.rgba())
        if len(colors) == 1:
            pen = QPen(QColor.fromRgba(colors.pop()), 3.0)
            pen.setCosmetic(True)
            self._runs.append((pen, []))
            rect = tile.boundingRect()
            dx, dy = owner.cell_pitch()
            self._lines = [
                QLineF(x * dx, rect.top(), x * dx, rect.bottom()) for x in range(columns.start, columns.stop + 1)
            ]
            self._lines.extend(
                QLineF(rect.left(), y * dy, rect.right(), y * dy) for y in range(rows.start, rows.stop + 1)
            )
            return
        last = None
        for row in rows:
            y = owner._y_for_row(row)
            for col in columns:
                prepared = owner._prepared_by_cell.get((col + 1, y))
                color = prepared.border if prepared else owner._empty_border
                if color != last:
                    pen = QPen(color, 3.0)
                    pen.setCosmetic(True)
                    self._runs.append((pen, []))
                    last = color
                self._runs[-1][1].append(owner._cell_rect(col, row))


@dataclass(frozen=True, slots=True)
class PreparedSelectionPaint:
    """Stored fill and frame for one selected cell. Ready to draw."""

    fill: QRectF
    border: QRectF


class _SelectionOverlayItem(QGraphicsItem):
    """Selection strokes above every tile, so a later cell cannot cover them."""

    def __init__(self, owner: FrameMatrixView) -> None:
        super().__init__()
        self._owner = weakref.ref(owner)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption, True)
        self.setZValue(1)

    def boundingRect(self) -> QRectF:  # type: ignore[override]
        owner = self._owner()
        if owner is None or sip.isdeleted(owner):
            return QRectF()
        width, height = owner._scene_extent(owner.matrix_width, owner.matrix_height)
        return QRectF(0.0, 0.0, width, height)

    def paint(  # type: ignore[override]
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        del widget
        owner = self._owner()
        if owner is None or sip.isdeleted(owner):
            return
        if not owner._selection_blocks or owner.lod_level() is MatrixLod.OVERVIEW:
            return
        from kraken_core.theme import scene_color

        pitch_x, pitch_y = owner.cell_pitch()
        width, height = owner.cell_size()
        margin = 2 / owner.zoom_factor()
        exposed = option.exposedRect.adjusted(-margin, -margin, margin, margin)
        first_col = math.ceil((exposed.left() - width) / pitch_x)
        last_col = math.floor(exposed.right() / pitch_x)
        first_row = math.ceil((exposed.top() - height) / pitch_y)
        last_row = math.floor(exposed.bottom() / pitch_y)
        color = QColor(scene_color("selection"))
        fill = QColor(color)
        fill.setAlphaF(0.2)
        pen = QPen(color, 3.0)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for block in owner._selection_blocks:
            left, right = max(first_col, block.x1 - 1), min(last_col, block.x2 - 1)
            top, bottom = sorted((owner._row_for_y(block.y1), owner._row_for_y(block.y2)))
            top, bottom = max(first_row, top), min(last_row, bottom)
            if left > right or top > bottom:
                continue
            if (pitch_x, pitch_y) == (width, height):
                bounds = owner._cell_rect(left, top).united(owner._cell_rect(right, bottom))
                painter.fillRect(bounds, fill)
                lines = [QLineF(x * width, bounds.top(), x * width, bounds.bottom()) for x in range(left, right + 2)]
                lines.extend(
                    QLineF(bounds.left(), y * height, bounds.right(), y * height) for y in range(top, bottom + 2)
                )
                painter.drawLines(lines)
            else:
                # Overlapping cells have distinct edges inside neighbouring cells.
                rects = [owner._cell_rect(x, y) for y in range(top, bottom + 1) for x in range(left, right + 1)]
                for rect in rects:
                    painter.fillRect(rect, fill)
                painter.drawRects(rects)


if TYPE_CHECKING:
    from kraken_core.frame_matrix.qt import FrameMatrixView
