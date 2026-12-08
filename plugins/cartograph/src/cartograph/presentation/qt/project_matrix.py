"""Frame catalog and preview source for an opened Cartograph project."""

import json
from pathlib import Path

import cv2
from kraken_core.frame_matrix.adapters.memory import MemoryThumbnailStore
from kraken_core.frame_matrix.models import MatrixAssetRef, MatrixItem, MatrixSession, MatrixViewportResult
from kraken_core.frame_matrix.qt import FrameMatrixWidget
from PyQt6.QtCore import QIODevice, QSaveFile, QSize, Qt
from PyQt6.QtGui import QImageReader

from cartograph.infrastructure.image_io import decode_image


def save_project(path, grid):
    payload = {
        "schema": "cartograph.grid.v1",
        "name": grid.name,
        "overlap_x": grid.overlap_x,
        "overlap_y": grid.overlap_y,
        "overlap_x_px": grid.overlap_x_px,
        "overlap_y_px": grid.overlap_y_px,
        "tiles": [
            {"path": str(tile.path.resolve()), "row": c.row, "col": c.col} for c, tile in sorted(grid.tiles.items())
        ],
    }
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf8")
    output = QSaveFile(str(path))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly) or output.write(data) != len(data) or not output.commit():
        raise OSError(output.errorString())


class FrameSource:
    def __init__(self, grid):
        self.items = {}
        for c, tile in grid.tiles.items():
            path = tile.path
            key = str(path.resolve())
            x, y = c.col + 1, c.row + 1
            self.items[x, y] = MatrixItem(
                key=key,
                x=x,
                y=y,
                status="ready",
                label=path.name,
                tooltip=key,
                asset=MatrixAssetRef(key, str(path.stat().st_mtime_ns), "image/png"),
            )

    def load_viewport(self, request, cancellation=None):
        items = []
        bounds = request.bounds
        positions = (
            (pos for pos in self.items if bounds.contains(*pos))
            if bounds.frame_count > len(self.items)
            else bounds.coordinates()
        )
        for pos in positions:
            if cancellation and cancellation.cancelled:
                break
            if pos in self.items:
                items.append(self.items[pos])
        return MatrixViewportResult(request, tuple(items))

    def load_asset(self, reference, *, width, height, cancellation=None):
        from PyQt6.QtCore import QBuffer, QByteArray

        reader = QImageReader(reference.source_key)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(QSize(width, height), Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        if image.isNull():
            pixels = decode_image(Path(reference.source_key), cv2.IMREAD_GRAYSCALE)
            h, w = pixels.shape
            scale = min(width / w, height / h)
            thumb = cv2.resize(
                pixels, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
            )
            ok, encoded = cv2.imencode(".png", thumb)
            if not ok:
                raise OSError(reference.source_key)
            return encoded.tobytes()
        data = QByteArray()
        buffer = QBuffer(data)
        if not buffer.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(buffer, "PNG"):
            raise OSError(f"Не удалось подготовить миниатюру {reference.source_key}")
        return bytes(data)


class ProjectMatrix(FrameMatrixWidget):
    def __init__(self, grid, source, parent):
        super().__init__(
            grid.col_count,
            grid.row_count,
            parent=parent,
            data_source=source,
            asset_source=source,
            thumbnail_store=MemoryThumbnailStore(),
        )
        self.set_session(MatrixSession(namespace=f"cartograph-{id(self)}", width=grid.col_count, height=grid.row_count))
