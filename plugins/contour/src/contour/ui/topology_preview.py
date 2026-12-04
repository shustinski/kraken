"""Read-only, same-scale view of a proposed change on its affected layer."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPixmap
from shapely import box, union_all

from contour.graphics_items import _shapely_polygon_parts_to_path
from contour.topology_trace import preview_change


def compare(snapshot, finding, limit, stop):
    patch = finding.patch
    bounds = patch.envelope
    old_site = getattr(finding, "old_xy", None)
    if old_site:
        old = snapshot.index.objects[finding.layer, snapshot.frame, finding.polygon_ids[0]]
        bounds = bounds.union(old.geometry).envelope
    left, top, right, bottom = bounds.bounds
    margin = max(4.0, max(right - left, bottom - top) * 0.6)
    clip = box(left - margin, top - margin, right + margin, bottom + margin)
    before, after = [], []
    removed = finding.kind in {"extra_metal", "narrow_bridge", "point_touch", "extra_via"}
    for obj in snapshot.index.query(finding.layer, clip):
        if stop.is_set():
            return None
        fragment = obj.geometry.intersection(clip)
        before.append(fragment)
        if obj.key[1] == snapshot.frame and obj.key[2] in finding.polygon_ids:
            if old_site:
                continue
            if removed:
                fragment = fragment.difference(patch)
        after.append(fragment)
    if not removed:
        after.append(patch.intersection(clip))
    message = preview_change(snapshot.index, snapshot.frame, finding, limit, stop.is_set)
    return message, clip.bounds, union_all(before), union_all(after)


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
