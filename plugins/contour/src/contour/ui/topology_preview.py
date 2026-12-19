"""Read-only, same-scale view of a proposed change on its affected layer."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPixmap

from contour._native import backend
from contour.graphics_items import _shapely_polygon_parts_to_path


def compare(snapshot, finding, limit, stop):
    return backend.inspection_compare(snapshot, finding, limit, stop)


def comparison_pixmap(bounds, before, after):
    left, top, right, bottom = bounds
    width, height = 120, 74
    scale = min((width - 4) / (right - left), (height - 4) / (bottom - top))
    image = QPixmap(width * 2 + 4, height + 23)
    image.fill(QColor("#26313a"))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, (caption, shape) in enumerate((("Сейчас", before), ("Гипотеза", after))):
            x = i * (width + 4)
            painter.setPen(QColor("white"))
            painter.drawText(QRectF(x, 0, width, 20), Qt.AlignmentFlag.AlignCenter, caption)
            painter.save()
            painter.translate(x + width / 2, 20 + height / 2)
            painter.scale(scale, scale)
            painter.translate(-(left + right) / 2, -(top + bottom) / 2)
            painter.fillPath(_shapely_polygon_parts_to_path(shape), QColor("#8bd6d6"))
            painter.restore()
    finally:
        painter.end()
    return image
