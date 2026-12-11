"""editor_scene: render pending neighbor frames."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil, floor, log2
from time import perf_counter

from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QImage,
    QPainter,
    QPixmap,
    QTransform,
)
from PyQt6.QtWidgets import (
    QGraphicsPixmapItem,
)

from contour.domain import PolygonData
from contour.graphics_items import (
    _hole_display_hidden,
)

from ...adapters.qt.image_conversion import cv_to_qimage


@dataclass(slots=True)
class _OverviewTile:
    images: QImage
    vectors: QImage
    image_item: QGraphicsPixmapItem
    vector_item: QGraphicsPixmapItem
    signatures: dict[str, tuple[object, ...]]
    frame_rects: dict[str, QRectF]
    rect: QRectF


class RenderPendingNeighborFramesMixin:
    def _render_pending_neighbor_frames(self) -> None:
        if getattr(self, "_neighbor_render_iterator", None) is not None:
            self._neighbor_render_pending = True
            return
        iterator = self._iter_render_pending_neighbor_frames()
        frames = self._pending_neighbor_frames or ()
        polygon_count = sum(len(frame[4]) for frame in frames if len(frame) > 4)
        if len(frames) < 64 and polygon_count < 256:
            for _ in iterator:
                pass
            return
        self._neighbor_render_iterator = iterator
        self._neighbor_render_pending = False
        if getattr(self, "_neighbor_render_timer", None) is None:
            self._neighbor_render_timer = QTimer(self)
            self._neighbor_render_timer.setSingleShot(True)
            self._neighbor_render_timer.timeout.connect(self._continue_neighbor_render)
        self._continue_neighbor_render()

    def _continue_neighbor_render(self) -> None:
        iterator = getattr(self, "_neighbor_render_iterator", None)
        if iterator is None:
            return
        started = perf_counter()
        while perf_counter() - started < 0.003:
            try:
                next(iterator)
            except StopIteration:
                self._neighbor_render_iterator = None
                if getattr(self, "_neighbor_render_pending", False):
                    self._neighbor_render_pending = False
                    self._neighbor_render_iterator = self._iter_render_pending_neighbor_frames()
                    self._neighbor_render_timer.start(0)
                return
        self._neighbor_render_timer.start(0)

    def _clear_neighbor_overview(self) -> None:
        for tile in getattr(self, "_neighbor_overview_tiles", {}).values():
            self.removeItem(tile.image_item)
            self.removeItem(tile.vector_item)
        self._neighbor_overview_tiles = {}
        self._neighbor_overview_configuration = None

    def _render_neighbor_overview(
        self, frames: list[tuple], cell_pixels: int, opacity: float, overlap: float
    ) -> Iterator[None]:
        """Rasterize visible neighbors into disjoint 256px spatial tiles.

        Raster and vector layers remain separate, preserving their stacking and
        per-frame opacity. Bounds used for frame picking never use tile bounds.
        """
        width, height = self._image_rect.width(), self._image_rect.height()
        scale = cell_pixels / max(width, height)
        tile_extent = 256 / scale
        step_x, step_y = width - overlap, height - overlap
        configuration = (cell_pixels, width, height, opacity, overlap, repr(self._display_settings))
        old_tiles = getattr(self, "_neighbor_overview_tiles", {})
        tiles = old_tiles if configuration == getattr(self, "_neighbor_overview_configuration", None) else {}
        self._neighbor_overview_configuration = configuration
        previous_detail = getattr(self, "_neighbor_render_cache", {})
        defer_publish = bool(previous_detail) or (bool(old_tiles) and tiles is not old_tiles)
        groups: dict[tuple[int, int], list[tuple]] = {}
        neighbor_bounds = []
        bounds = QRectF(self._image_rect)
        for frame in frames:
            column, row, image, image_path = frame[:4]
            if column == 0 and row == 0:
                continue
            rect = QRectF(column * step_x, row * step_y, width, height)
            polygons = frame[4] if len(frame) > 4 else []
            source_size = frame[5] if len(frame) > 5 else None
            signature = (
                image.cacheKey() if isinstance(image, QImage) else id(image),
                tuple(id(polygon) for polygon in polygons),
                source_size,
                column,
                row,
            )
            entry = (str(image_path), signature, rect, image, polygons, source_size)
            neighbor_bounds.append((str(image_path), rect))
            bounds = bounds.united(rect)
            for tile_y in range(floor(rect.top() / tile_extent), ceil(rect.bottom() / tile_extent)):
                for tile_x in range(floor(rect.left() / tile_extent), ceil(rect.right() / tile_extent)):
                    groups.setdefault((tile_x, tile_y), []).append(entry)
            yield
        self._neighbor_frame_bounds = neighbor_bounds
        for key in tiles.keys() - groups.keys():
            tile = tiles[key]
            self.removeItem(tile.image_item)
            self.removeItem(tile.vector_item)
        retained = {}
        for key, entries in groups.items():
            signatures = {entry[0]: entry[1] for entry in entries}
            tile = tiles.get(key)
            if tile is None:
                images = QImage(256, 256, QImage.Format.Format_ARGB32_Premultiplied)
                vectors = QImage(256, 256, QImage.Format.Format_ARGB32_Premultiplied)
                images.fill(0)
                vectors.fill(0)
                image_item, vector_item = QGraphicsPixmapItem(), QGraphicsPixmapItem()
                rect = QRectF(key[0] * tile_extent, key[1] * tile_extent, tile_extent, tile_extent)
                for item, z in ((image_item, -20), (vector_item, -19)):
                    item.setZValue(z)
                    item.setPos(rect.topLeft())
                    item.setScale(1 / scale)
                    item.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
                    item.hide()
                    self.addItem(item)
                    self._neighbor_frame_items.append(item)
                tile = _OverviewTile(images, vectors, image_item, vector_item, {}, {}, rect)
            retained[key] = tile
            if tile.signatures == signatures:
                continue
            # With overlapping frames every contributor to a changed tile must
            # be repainted in source order. Disjoint frames update in place.
            rebuild = bool(overlap)
            if rebuild:
                tile.images.fill(0)
                tile.vectors.fill(0)
            image_painter, vector_painter = QPainter(tile.images), QPainter(tile.vectors)
            try:
                for removed in tile.signatures.keys() - signatures.keys():
                    rect = tile.frame_rects[removed]
                    target = QRectF(
                        (rect.x() - tile.rect.x()) * scale,
                        (rect.y() - tile.rect.y()) * scale,
                        width * scale,
                        height * scale,
                    )
                    for painter in (image_painter, vector_painter):
                        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                        painter.fillRect(target, Qt.GlobalColor.transparent)
                        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
                for path, signature, rect, image, polygons, source_size in entries:
                    if not rebuild and tile.signatures.get(path) == signature:
                        yield
                        continue
                    target = QRectF(
                        (rect.x() - tile.rect.x()) * scale,
                        (rect.y() - tile.rect.y()) * scale,
                        width * scale,
                        height * scale,
                    )
                    vector_changed = rebuild or tile.signatures.get(path, ())[1:] != signature[1:]
                    if not rebuild:
                        for painter in (image_painter, vector_painter) if vector_changed else (image_painter,):
                            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                            painter.fillRect(target, Qt.GlobalColor.transparent)
                            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
                    source = image if isinstance(image, QImage) else cv_to_qimage(image)
                    image_painter.setOpacity(opacity)
                    image_painter.drawImage(target, source)
                    if polygons and vector_changed:
                        raster = self._neighbor_overview_vectors(
                            polygons,
                            source_size or (source.width(), source.height()),
                            max(1, ceil(width * scale)),
                            max(1, ceil(height * scale)),
                        )
                        vector_painter.setOpacity(opacity)
                        vector_painter.drawImage(target, raster)
                    yield
            finally:
                image_painter.end()
                vector_painter.end()
            tile.signatures = signatures
            tile.frame_rects = {entry[0]: entry[2] for entry in entries}
            tile.image_item.setPixmap(QPixmap.fromImage(tile.images))
            tile.vector_item.setPixmap(QPixmap.fromImage(tile.vectors))
            if not defer_publish:
                tile.image_item.show()
                tile.vector_item.show()
            yield
        for key, tile in old_tiles.items():
            if retained.get(key) is not tile and tile.image_item.scene() is self:
                self.removeItem(tile.image_item)
                self.removeItem(tile.vector_item)
        for previous in previous_detail.values():
            for item in previous[1]:
                self.removeItem(item)
            yield
        self._neighbor_render_cache = {}
        self._neighbor_overview_tiles = retained
        self._neighbor_frame_items = [
            item for tile in retained.values() for item in (tile.image_item, tile.vector_item)
        ]
        for item in self._neighbor_frame_items:
            item.show()
        self._neighbor_frame_paths = {}
        self._neighbor_frame_bounds = neighbor_bounds
        self._neighbor_grid_bounds = bounds if neighbor_bounds else None
        # Tile padding is transparent and must not enlarge the navigable field.
        self.setSceneRect(bounds)
        self.update(bounds)

    def _neighbor_overview_vectors(
        self, polygons: list[PolygonData], source_size: tuple[int, int], width: int, height: int
    ) -> QImage:
        raster = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
        raster.fill(0)
        painter = QPainter(raster)
        painter.scale(width / max(1, source_size[0]), height / max(1, source_size[1]))
        by_id = {polygon.id: polygon for polygon in polygons}
        holes: dict[int, list[PolygonData]] = {}
        for polygon in polygons:
            if polygon.is_hole and polygon.parent_id is not None:
                holes.setdefault(polygon.parent_id, []).append(polygon)
        try:
            for polygon in polygons:
                if polygon.is_hole and _hole_display_hidden(polygon, by_id):
                    continue
                item = self._neighbor_vector_item(polygon, "", 1.0, holes.get(polygon.id, []))
                painter.setPen(item.pen())
                painter.setBrush(item.brush())
                painter.drawPath(item.path())
        finally:
            painter.end()
        return raster

    def _iter_render_pending_neighbor_frames(self) -> Iterator[None]:
        frames = self._pending_neighbor_frames
        if frames is None:
            return
        self._main_frame_item.setVisible(bool(self._pending_neighbor_show_main_frame))
        if self._image_rect.width() <= 1.0 or self._image_rect.height() <= 1.0:
            return
        opacity = self._pending_neighbor_opacity
        overlap_pixels = self._pending_neighbor_overlap_pixels
        main_width = float(self._image_rect.width())
        main_height = float(self._image_rect.height())
        overlap = max(0.0, min(float(overlap_pixels), min(main_width, main_height) - 1.0))
        step_x = max(1.0, main_width - overlap)
        step_y = max(1.0, main_height - overlap)
        bounds = QRectF(self._image_rect)
        clamped_opacity = max(0.05, min(1.0, float(opacity)))
        views = self.views()
        zoom = abs(views[0].transform().m11()) if views else 1.0
        screen_extent = max(main_width, main_height) * zoom
        if len(frames) >= 64 and screen_extent <= 128:
            cell_pixels = max(1, 2 ** ceil(log2(max(1.0, screen_extent))))
            yield from self._render_neighbor_overview(frames, cell_pixels, clamped_opacity, overlap)
            return
        neighbor_bounds: list[tuple[str, QRectF]] = []
        cache = getattr(self, "_neighbor_render_cache", {})
        retained = {}
        frame_items = []
        frame_paths = {}
        for frame in frames:
            column_offset, row_offset, image, image_path = frame[:4]
            polygons = frame[4] if len(frame) > 4 else []
            source_size = frame[5] if len(frame) > 5 else None
            if column_offset == 0 and row_offset == 0:
                continue
            raster_size = (
                max(16, 2 ** ceil(log2(max(1.0, screen_extent)))) if len(polygons) >= 16 and screen_extent <= 256 else 0
            )
            signature = (
                column_offset,
                row_offset,
                image.cacheKey() if isinstance(image, QImage) else id(image),
                tuple(id(polygon) for polygon in polygons),
                source_size,
                main_width,
                main_height,
                clamped_opacity,
                overlap,
                repr(self._display_settings),
                raster_size,
            )
            previous = cache.get(str(image_path))
            if previous is not None and previous[0] == signature:
                retained[str(image_path)] = previous
                frame_items.extend(previous[1])
                frame_paths.update((item, str(image_path)) for item in previous[1])
                neighbor_bounds.append((str(image_path), previous[2]))
                bounds = bounds.united(previous[2])
                yield
                continue
            created = []
            pixmap = QPixmap.fromImage(image if isinstance(image, QImage) else cv_to_qimage(image))
            if pixmap.isNull():
                continue
            if previous is not None and previous[0][:2] == signature[:2] and previous[0][3:] == signature[3:]:
                image_item = previous[1][0]
                image_item.setPixmap(pixmap)
                image_item.setTransform(
                    QTransform.fromScale(main_width / pixmap.width(), main_height / pixmap.height())
                )
                retained[str(image_path)] = (signature, previous[1], previous[2])
                frame_items.extend(previous[1])
                frame_paths.update((item, str(image_path)) for item in previous[1])
                neighbor_bounds.append((str(image_path), previous[2]))
                bounds = bounds.united(previous[2])
                yield
                continue
            item = QGraphicsPixmapItem(pixmap)
            item.setZValue(-20)
            item.setOpacity(clamped_opacity)
            item.setToolTip(str(image_path))
            scale_x = main_width / max(1, pixmap.width())
            scale_y = main_height / max(1, pixmap.height())
            item.setTransform(QTransform.fromScale(scale_x, scale_y))
            item.setPos(float(column_offset) * step_x, float(row_offset) * step_y)
            item.hide()
            frame_rect = QRectF(item.pos().x(), item.pos().y(), main_width, main_height)
            neighbor_bounds.append((str(image_path), frame_rect))
            self.addItem(item)
            self._neighbor_frame_items.append(item)
            created.append(item)
            bounds = bounds.united(QRectF(item.pos().x(), item.pos().y(), main_width, main_height))
            if polygons:
                source_width, source_height = source_size or (pixmap.width(), pixmap.height())
                vector_transform = QTransform.fromScale(
                    main_width / max(1, int(source_width)),
                    main_height / max(1, int(source_height)),
                )
                holes_by_parent: dict[int, list[PolygonData]] = {}
                for polygon in polygons:
                    if polygon.is_hole and polygon.parent_id is not None:
                        holes_by_parent.setdefault(int(polygon.parent_id), []).append(polygon)
                raster = None
                painter = None
                if raster_size:
                    raster = QImage(raster_size, raster_size, QImage.Format.Format_ARGB32_Premultiplied)
                    raster.fill(0)
                    painter = QPainter(raster)
                    painter.scale(raster_size / max(1, source_width), raster_size / max(1, source_height))
                polygons_by_id = {polygon.id: polygon for polygon in polygons}
                for polygon in polygons:
                    if polygon.is_hole and _hole_display_hidden(
                        polygon,
                        polygons_by_id,
                    ):
                        continue
                    cutouts = [] if polygon.is_hole else holes_by_parent.get(int(polygon.id), [])
                    path_item = self._neighbor_vector_item(
                        polygon,
                        str(image_path),
                        clamped_opacity,
                        cutouts,
                    )
                    if painter is not None:
                        painter.setPen(path_item.pen())
                        painter.setBrush(path_item.brush())
                        painter.drawPath(path_item.path())
                        continue
                    path_item.setZValue(-18.9 if polygon.is_hole else -19)
                    path_item.setTransform(vector_transform)
                    path_item.setPos(item.pos())
                    path_item.hide()
                    self.addItem(path_item)
                    self._neighbor_frame_items.append(path_item)
                    created.append(path_item)
                if painter is not None:
                    painter.end()
                    vector_item = QGraphicsPixmapItem(QPixmap.fromImage(raster))
                    vector_item.setTransform(QTransform.fromScale(main_width / raster_size, main_height / raster_size))
                    vector_item.setPos(item.pos())
                    vector_item.setZValue(-19)
                    vector_item.setOpacity(clamped_opacity)
                    vector_item.hide()
                    self.addItem(vector_item)
                    self._neighbor_frame_items.append(vector_item)
                    created.append(vector_item)
            retained[str(image_path)] = (signature, created, frame_rect)
            frame_items.extend(created)
            frame_paths.update((item, str(image_path)) for item in created)
            yield
        for path, previous in cache.items():
            if retained.get(path) is not previous and (path not in retained or retained[path][1] is not previous[1]):
                for item in previous[1]:
                    self.removeItem(item)
            yield
        self._clear_neighbor_overview()
        self._neighbor_render_cache = retained
        self._neighbor_frame_items = frame_items
        for item in frame_items:
            item.show()
        self._neighbor_frame_paths = frame_paths
        self._neighbor_frame_bounds = neighbor_bounds
        self._neighbor_grid_bounds = bounds if self._neighbor_frame_items else None
        self._update_scene_rect()
        self.update(self.sceneRect())
