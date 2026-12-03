"""A placed matrix frame with raster and vector geometry in source pixel coordinates."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt
from PyQt6.QtGui import QPainter, QPainterPath, QPen, QPixmap, QTransform
from PyQt6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem, QWidget


class PlacedFrameItem(QGraphicsItem):
    """Add a visible stitch tile to the matrix scene using its pixel-to-scene affine.

    The preview covers the entire uncropped source frame. Vector paths use the
    original pixel coordinates even when a different preview resolution arrives.
    """

    def __init__(self, source_size: QSize, pixel_to_scene: QTransform) -> None:
        super().__init__()
        if source_size.isEmpty():
            raise ValueError("source dimensions must be positive")
        if not pixel_to_scene.isAffine() or not pixel_to_scene.isInvertible():
            raise ValueError("placement requires an invertible affine transform")
        self._bounds = QRectF(0, 0, source_size.width(), source_size.height())
        self._preview = QPixmap()
        self._vectors = QPainterPath()
        self._pen = QPen()
        self.setTransform(pixel_to_scene)
        self.setZValue(0.5)  # Above grid tiles, below the matrix selection overlay.
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def boundingRect(self) -> QRectF:
        return QRectF(self._bounds)

    def set_preview(self, preview: QPixmap) -> None:
        self._preview = QPixmap(preview)
        self.update()

    def set_vectors(self, path: QPainterPath, pen: QPen) -> None:
        self._vectors = QPainterPath(path)
        self._pen = QPen(pen)
        self.update()

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None) -> None:
        painter.save()
        painter.setClipRect(self._bounds, Qt.ClipOperation.IntersectClip)
        if not self._preview.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self._bounds, self._preview, QRectF(self._preview.rect()))
        if not self._vectors.isEmpty():
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.strokePath(self._vectors, self._pen)
        painter.restore()
