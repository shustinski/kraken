"""Independent, read-only CZI document viewer with viewport tile loading."""

from __future__ import annotations

import io
import math
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
    QFileDialog,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kraken_core.frame_matrix.adapters.memory import MemoryThumbnailStore
from kraken_core.frame_matrix.cache import ThumbnailCacheCoordinator
from kraken_core.frame_matrix.ports import CancellationFlag
from kraken_core.frame_matrix.storage import StoreNamespace, ThumbnailKey
from kraken_core.raster import CziRasterSource


_TILE = 256
_TILE_ITEMS = 128
_TILE_BYTES = 64 * 1024 * 1024
_MAX_DOCUMENTS = 8
_CHANNEL_COLORS = ((1.0, 1.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.2, 0.2), (0.2, 0.4, 1.0))


def _prioritized_tiles(
    first_x: int, last_x: int, first_y: int, last_y: int, center_x: int, center_y: int, *, limit: int
):
    """Enumerate nearest viewport tiles without materializing a huge tile grid."""
    if first_x > last_x or first_y > last_y or limit <= 0:
        return
    center_x = min(last_x, max(first_x, center_x))
    center_y = min(last_y, max(first_y, center_y))
    emitted = 0
    radius = 0
    while emitted < limit:
        found = False
        for y in range(max(first_y, center_y - radius), min(last_y, center_y + radius) + 1):
            for x in range(max(first_x, center_x - radius), min(last_x, center_x + radius) + 1):
                if max(abs(x - center_x), abs(y - center_y)) != radius:
                    continue
                yield x, y
                found = True
                emitted += 1
                if emitted >= limit:
                    return
        if not found and radius > max(last_x - first_x, last_y - first_y):
            return
        radius += 1


def _scale_bar(pixel_size_um: float | None, zoom: float) -> tuple[float, float] | None:
    if pixel_size_um is None or pixel_size_um <= 0 or zoom <= 0:
        return None
    target_um = 100 * pixel_size_um / zoom
    decade = 10 ** math.floor(math.log10(target_um))
    microns = max(value * decade for value in (0.1, 0.2, 0.5, 1, 2, 5, 10) if value * decade <= target_um)
    return microns, microns * zoom / pixel_size_um


class _RasterView(QGraphicsView):
    viewportChanged = pyqtSignal()
    regionSelected = pyqtSignal(QRectF)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.horizontalScrollBar().valueChanged.connect(self.viewportChanged)
        self.verticalScrollBar().valueChanged.connect(self.viewportChanged)
        self._selecting = False
        self._selection_start: QPointF | None = None
        self.pixel_size_um: float | None = None

    def set_selecting(self, enabled: bool) -> None:
        self._selecting = enabled
        self._selection_start = None
        self.setDragMode(QGraphicsView.DragMode.NoDrag if enabled else QGraphicsView.DragMode.ScrollHandDrag)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._selecting and event.button() == Qt.MouseButton.LeftButton:
            self._selection_start = self.mapToScene(event.position().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._selecting and self._selection_start is not None and event.button() == Qt.MouseButton.LeftButton:
            end = self.mapToScene(event.position().toPoint())
            selection = QRectF(self._selection_start, end).normalized().intersected(self.sceneRect())
            self._selection_start = None
            if selection.width() >= 1 and selection.height() >= 1:
                self.regionSelected.emit(selection)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        steps = event.angleDelta().y() / 120
        if steps:
            zoom = self.transform().m11()
            factor = 1.2**steps
            if 0.01 <= zoom * factor <= 32:
                self.scale(factor, factor)
                self.viewportChanged.emit()
            event.accept()
            return
        super().wheelEvent(event)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.viewportChanged.emit()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        super().paintEvent(event)
        bar = _scale_bar(self.pixel_size_um, self.transform().m11())
        if bar is None:
            return
        microns, pixels = bar
        painter = QPainter(self.viewport())
        painter.fillRect(10, self.viewport().height() - 42, int(pixels) + 20, 35, QColor(0, 0, 0, 170))
        painter.setPen(QPen(QColor("white"), 2))
        y = self.viewport().height() - 16
        painter.drawLine(20, y, 20 + int(pixels), y)
        painter.drawLine(20, y - 4, 20, y + 4)
        painter.drawLine(20 + int(pixels), y - 4, 20 + int(pixels), y + 4)
        painter.drawText(20, y - 9, f"{microns:g} мкм")
        painter.end()


class _MinimapView(QGraphicsView):
    navigated = pyqtSignal(QPointF)

    def __init__(self, scene: QGraphicsScene, parent: QWidget) -> None:
        super().__init__(scene, parent)
        self.setFixedSize(180, 140)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self.navigated.emit(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mousePressEvent(event)


def _display_rgb(
    planes: list[np.ndarray], *, black: float, white: float, gamma: float, brightness: float, contrast: float
) -> np.ndarray:
    if not planes:
        raise ValueError("no visible CZI channels")
    shape = planes[0].shape[:2]
    result = np.zeros((*shape, 3), dtype=np.float32)
    span = max(1.0, white - black)
    for index, plane in enumerate(planes):
        if plane.shape[:2] != shape:
            raise ValueError("CZI channels have different ROI shapes")
        values = np.clip((plane.astype(np.float32) - black) / span, 0.0, 1.0)
        values = np.clip((values - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
        values = np.power(values, 1.0 / gamma)
        if values.ndim == 3 and values.shape[2] >= 3:
            result += values[:, :, :3][:, :, ::-1]
        else:
            tint = np.asarray(_CHANNEL_COLORS[index % len(_CHANNEL_COLORS)], dtype=np.float32)
            result += values.reshape(*shape, -1)[:, :, 0, None] * tint
    return np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)


class CziDocumentView(QWidget):
    """One independently owned CZI document; Qt objects stay on the GUI thread."""

    def __init__(self, path: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.source = CziRasterSource(path)
        self._store = MemoryThumbnailStore()
        self._store.open(StoreNamespace("czi-view", self.source.identity))
        self._cache = ThumbnailCacheCoordinator(self._store, ram_items=128, ram_bytes=32 * 1024 * 1024, max_pending=96)
        self._cancellation = CancellationFlag()
        self._generation = 0
        self._pending: dict[tuple[int, int, int], object] = {}
        self._tiles: OrderedDict[tuple[int, int, int], QGraphicsPixmapItem] = OrderedDict()
        self._selection: tuple[int, int, int, int] | None = None
        self._selection_item: QGraphicsRectItem | None = None
        self._closed = False
        self._language = "ru"
        self._scene_index = self.source.scenes[0].index
        self._visible_channels = [self.source.scenes[0].dimensions.get("C", (0, 1))[0]]
        self._black = 0.0
        self._white = 65535.0 if self.source.scenes[0].dtype == "uint16" else 255.0
        self._gamma = 1.0
        self._brightness = 0.0
        self._contrast = 1.0

        self.view = _RasterView(self)
        self.view.setObjectName("cziRasterViewport")
        self.view.viewportChanged.connect(self._schedule_viewport)
        self.view.viewportChanged.connect(self._update_minimap_viewport)
        self.view.regionSelected.connect(self._select_viewport_region)
        self.minimap = _MinimapView(self.view.scene(), self)
        self.minimap.setObjectName("cziMinimap")
        self.minimap.navigated.connect(self._navigate_minimap)
        self._minimap_viewport = QGraphicsRectItem()
        self._minimap_viewport.setPen(QPen(QColor("#66c6ff"), 1))
        self._minimap_viewport.setZValue(200)
        self.view.scene().addItem(self._minimap_viewport)
        self.status = QLabel("Загрузка…", self)
        self.selection_status = QLabel("", self)
        self.scene_box = QComboBox(self)
        for scene in self.source.scenes:
            self.scene_box.addItem(f"Сцена {scene.index}", scene.index)
        self.scene_box.currentIndexChanged.connect(self._change_scene)
        self.channel_box = QComboBox(self)
        self.channel_box.currentIndexChanged.connect(self._change_channel)
        self.channels_layout = QHBoxLayout()
        self.channel_checks: dict[int, QCheckBox] = {}
        self.z_box = QSpinBox(self)
        self.t_box = QSpinBox(self)
        self.z_box.valueChanged.connect(self._invalidate)
        self.t_box.valueChanged.connect(self._invalidate)
        self._configure_dimensions()
        self.gamma_box = QDoubleSpinBox(self)
        self.gamma_box.setRange(0.1, 10.0)
        self.gamma_box.setSingleStep(0.1)
        self.gamma_box.setValue(1.0)
        self.gamma_box.valueChanged.connect(self._change_gamma)
        self.black_box = QDoubleSpinBox(self)
        self.white_box = QDoubleSpinBox(self)
        for box in (self.black_box, self.white_box):
            box.setRange(0, 4_294_967_295)
            box.setDecimals(0)
        self.black_box.setValue(self._black)
        self.white_box.setValue(self._white)
        self.brightness_box = QDoubleSpinBox(self)
        self.brightness_box.setRange(-1, 1)
        self.brightness_box.setSingleStep(0.05)
        self.contrast_box = QDoubleSpinBox(self)
        self.contrast_box.setRange(0.01, 10)
        self.contrast_box.setSingleStep(0.1)
        self.contrast_box.setValue(1)
        for box in (self.black_box, self.white_box, self.brightness_box, self.contrast_box):
            box.valueChanged.connect(self._change_levels)
        self.auto_button = QPushButton("Автоуровни", self)
        self.auto_button.clicked.connect(self.auto_display_range)
        self.histogram_button = QPushButton("Гистограмма", self)
        self.histogram_button.clicked.connect(self._show_histogram)
        self.fit_button = QPushButton("Вместить", self)
        self.fit_button.clicked.connect(self.fit_window)
        self.native_button = QPushButton("1:1", self)
        self.native_button.clicked.connect(self.native_size)
        self.selection_button = QPushButton("Выделить область", self)
        self.selection_button.setCheckable(True)
        self.selection_button.toggled.connect(self.view.set_selecting)
        self.raw_button = QPushButton("Сохранить исходные данные…", self)
        self.raw_button.clicked.connect(self._choose_raw_export)
        self.display_button = QPushButton("Сохранить изображение…", self)
        self.display_button.clicked.connect(self._choose_display_export)
        self.metadata_button = QPushButton("Метаданные…", self)
        self.metadata_button.clicked.connect(self._show_metadata)

        controls = QHBoxLayout()
        for widget in (
            QLabel("Сцена:"),
            self.scene_box,
            QLabel("Канал:"),
            self.channel_box,
            QLabel("Z:"),
            self.z_box,
            QLabel("T:"),
            self.t_box,
            QLabel("Гамма:"),
            self.gamma_box,
            self.fit_button,
            self.native_button,
            self.selection_button,
        ):
            controls.addWidget(widget)
        controls.addStretch(1)
        channel_controls = QHBoxLayout()
        channel_controls.addWidget(QLabel("Видимые каналы:"))
        channel_controls.addLayout(self.channels_layout)
        channel_controls.addStretch(1)
        display_controls = QHBoxLayout()
        for widget in (
            QLabel("Чёрный:"),
            self.black_box,
            QLabel("Белый:"),
            self.white_box,
            QLabel("Яркость:"),
            self.brightness_box,
            QLabel("Контраст:"),
            self.contrast_box,
            self.auto_button,
            self.histogram_button,
        ):
            display_controls.addWidget(widget)
        display_controls.addStretch(1)
        exports = QHBoxLayout()
        exports.addWidget(self.raw_button)
        exports.addWidget(self.display_button)
        exports.addWidget(self.metadata_button)
        exports.addStretch(1)
        exports.addWidget(self.selection_status)
        exports.addWidget(self.status)
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addLayout(channel_controls)
        layout.addLayout(display_controls)
        viewport_row = QHBoxLayout()
        viewport_row.addWidget(self.view, 1)
        viewport_row.addWidget(self.minimap)
        layout.addLayout(viewport_row, 1)
        layout.addLayout(exports)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(20)
        self._poll_timer.timeout.connect(self._poll)
        self._viewport_timer = QTimer(self)
        self._viewport_timer.setSingleShot(True)
        self._viewport_timer.setInterval(40)
        self._viewport_timer.timeout.connect(self._request_viewport)
        self._reset_scene()

    @property
    def visible_tile_count(self) -> int:
        return len(self._tiles)

    def _scene(self):
        return next(scene for scene in self.source.scenes if scene.index == self._scene_index)

    def _configure_dimensions(self) -> None:
        scene = self._scene()
        for checkbox in self.channel_checks.values():
            self.channels_layout.removeWidget(checkbox)
            checkbox.deleteLater()
        self.channel_checks.clear()
        self.channel_box.blockSignals(True)
        self.channel_box.clear()
        start, count = scene.dimensions.get("C", (0, 1))
        for offset in range(count):
            label = scene.channels[offset] if offset < len(scene.channels) else str(start + offset)
            self.channel_box.addItem(label, start + offset)
            checkbox = QCheckBox(label, self)
            checkbox.setChecked(offset == 0)
            checkbox.toggled.connect(self._change_visible_channels)
            self.channels_layout.addWidget(checkbox)
            self.channel_checks[start + offset] = checkbox
        self.channel_box.blockSignals(False)
        for dim, box in (("Z", self.z_box), ("T", self.t_box)):
            first, count = scene.dimensions.get(dim, (0, 1))
            box.blockSignals(True)
            box.setRange(first, first + count - 1)
            box.setValue(first)
            box.setEnabled(count > 1)
            box.blockSignals(False)
        self._visible_channels = [start]

    def _reset_scene(self) -> None:
        scene = self._scene()
        self.view.pixel_size_um = scene.pixel_size_um[0]
        self._selection = None
        self.selection_status.clear()
        if self._selection_item is not None:
            self.view.scene().removeItem(self._selection_item)
            self._selection_item = None
        self.view.scene().setSceneRect(QRectF(0, 0, scene.bounds[2], scene.bounds[3]))
        self.minimap.fitInView(self.view.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._invalidate()
        QTimer.singleShot(0, self.fit_window)

    def _change_scene(self) -> None:
        index = self.scene_box.currentData()
        if index is None:
            return
        self._scene_index = int(index)
        self._configure_dimensions()
        self._reset_scene()

    def _change_channel(self) -> None:
        channel = self.channel_box.currentData()
        if channel is not None:
            self.set_channel(int(channel))

    def set_channel(self, channel: int) -> None:
        start, count = self._scene().dimensions.get("C", (0, 1))
        if not start <= channel < start + count:
            raise ValueError("CZI channel outside range")
        self._visible_channels = [channel]
        self.channel_box.blockSignals(True)
        self.channel_box.setCurrentIndex(channel - start)
        self.channel_box.blockSignals(False)
        for coordinate, checkbox in self.channel_checks.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(coordinate == channel)
            checkbox.blockSignals(False)
        self._invalidate()

    def _change_visible_channels(self) -> None:
        selected = tuple(channel for channel, checkbox in self.channel_checks.items() if checkbox.isChecked())
        if selected:
            self._visible_channels = list(selected)
            self._invalidate()

    def set_visible_channels(self, channels: tuple[int, ...]) -> None:
        if not channels or any(channel not in self.channel_checks for channel in channels):
            raise ValueError("invalid CZI channel selection")
        for coordinate, checkbox in self.channel_checks.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(coordinate in channels)
            checkbox.blockSignals(False)
        self._visible_channels = list(channels)
        self._invalidate()

    def _change_gamma(self, value: float) -> None:
        self._gamma = value
        self._invalidate()

    def _change_levels(self) -> None:
        if self.white_box.value() <= self.black_box.value():
            return
        self.set_display(
            black=self.black_box.value(),
            white=self.white_box.value(),
            gamma=self.gamma_box.value(),
            brightness=self.brightness_box.value(),
            contrast=self.contrast_box.value(),
        )

    def set_display(
        self,
        *,
        black: float,
        white: float,
        gamma: float | None = None,
        brightness: float | None = None,
        contrast: float | None = None,
    ) -> None:
        gamma = self._gamma if gamma is None else float(gamma)
        brightness = self._brightness if brightness is None else float(brightness)
        contrast = self._contrast if contrast is None else float(contrast)
        if not 0 <= black < white or gamma <= 0 or contrast <= 0 or not -1 <= brightness <= 1:
            raise ValueError("invalid CZI display range")
        self._black, self._white = float(black), float(white)
        self._gamma, self._brightness, self._contrast = gamma, brightness, contrast
        for box, value in (
            (self.black_box, black),
            (self.white_box, white),
            (self.gamma_box, gamma),
            (self.brightness_box, brightness),
            (self.contrast_box, contrast),
        ):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        self._invalidate()

    def _sample_raw(self) -> np.ndarray:
        x, y, width, height = self._selected_roi()
        sample = (x, y, min(width, 256), min(height, 256))
        scene = self._scene()
        plane = {dim: box.value() for dim, box in (("Z", self.z_box), ("T", self.t_box)) if dim in scene.dimensions}
        if "C" in scene.dimensions:
            plane["C"] = self._visible_channels[0]
        return self.source.read_roi(self._scene_index, sample, plane=plane)

    def histogram(self, *, bins: int = 256) -> tuple[np.ndarray, np.ndarray]:
        if bins < 2 or bins > 4096:
            raise ValueError("histogram bins outside range")
        return np.histogram(self._sample_raw(), bins=bins)

    def auto_display_range(self) -> tuple[float, float]:
        image = self._sample_raw()
        black, white = (float(value) for value in np.percentile(image, (1, 99)))
        if white <= black:
            white = black + 1
        self.set_display(black=black, white=white)
        return black, white

    def _show_histogram(self) -> None:
        try:
            counts, edges = self.histogram(bins=128)
        except Exception as exc:
            QMessageBox.critical(self, "CZI", str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Гистограмма")
        layout = QVBoxLayout(dialog)
        image = QPixmap(512, 200)
        image.fill(QColor("#151b28"))
        painter = QPainter(image)
        painter.setPen(QColor("#66c6ff"))
        peak = max(1, int(counts.max()))
        for index, count in enumerate(counts):
            x = index * 4
            painter.drawLine(x, 180, x, 180 - int(count / peak * 160))
        painter.end()
        label = QLabel(dialog)
        label.setPixmap(image)
        layout.addWidget(label)
        layout.addWidget(QLabel(f"{edges[0]:.0f}–{edges[-1]:.0f} · {int(counts.sum())} пикселей", dialog))
        dialog.exec()

    def _invalidate(self) -> None:
        if self._closed:
            return
        self._generation += 1
        self._cancellation.cancel()
        self._cancellation = CancellationFlag()
        self._cache.change_generation()
        self._pending.clear()
        for tile in self._tiles.values():
            self.view.scene().removeItem(tile)
        self._tiles.clear()
        self._schedule_viewport()

    def _schedule_viewport(self) -> None:
        if not self._closed:
            self._viewport_timer.start()

    def _update_minimap_viewport(self) -> None:
        if not self._closed:
            visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
            self._minimap_viewport.setRect(visible.intersected(self.view.sceneRect()))

    def _navigate_minimap(self, position: QPointF) -> None:
        self.view.centerOn(position)
        self._update_minimap_viewport()
        self._schedule_viewport()

    def fit_window(self) -> None:
        self.view.fitInView(self.view.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._schedule_viewport()

    def native_size(self) -> None:
        self.view.resetTransform()
        self._schedule_viewport()

    def _request_viewport(self) -> None:
        if self._closed:
            return
        scene = self._scene()
        visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect().intersected(self.view.sceneRect())
        if visible.isEmpty():
            return
        zoom = max(0.01, self.view.transform().m11())
        level = min(scene.levels - 1, max(0, math.floor(math.log2(1 / zoom)))) if zoom < 1 else 0
        self._enqueue_level(level, visible)
        self.status.setText("Загрузка…" if self._pending else "Готово")
        if self._pending:
            self._poll_timer.start()

    def _enqueue_level(self, level: int, visible: QRectF) -> None:
        scene = self._scene()
        span = _TILE * (2**level)
        first_x = max(0, int(visible.left()) // span)
        last_x = min((scene.bounds[2] - 1) // span, int(visible.right()) // span)
        first_y = max(0, int(visible.top()) // span)
        last_y = min((scene.bounds[3] - 1) // span, int(visible.bottom()) // span)
        cancellation = self._cancellation
        channels = tuple(self._visible_channels)
        plane = {dim: box.value() for dim, box in (("Z", self.z_box), ("T", self.t_box)) if dim in scene.dimensions}
        display = (self._black, self._white, self._gamma, self._brightness, self._contrast)
        center_x = int(visible.center().x()) // span
        center_y = int(visible.center().y()) // span
        for tile_x, tile_y in _prioritized_tiles(first_x, last_x, first_y, last_y, center_x, center_y, limit=96):
            slot = (tile_x, tile_y, level)
            if slot in self._tiles or slot in self._pending:
                continue
            local_x, local_y = tile_x * span, tile_y * span
            width = min(span, scene.bounds[2] - local_x)
            height = min(span, scene.bounds[3] - local_y)
            roi = (scene.bounds[0] + local_x, scene.bounds[1] + local_y, width, height)
            key = ThumbnailKey(
                source_key=f"{self.source.identity}:{scene.index}:{roi}:{channels}:{plane}:{display}",
                source_revision=self.source.identity,
                lod=level,
                width=width,
                height=height,
            )

            def produce(
                roi=roi, level=level, channels=channels, plane=plane, display=display, cancellation=cancellation
            ):
                planes = [
                    self.source.read_roi(
                        scene.index,
                        roi,
                        plane={**plane, **({"C": channel} if "C" in scene.dimensions else {})},
                        level=level,
                        cancellation=cancellation,
                    )
                    for channel in channels
                ]
                rgb = _display_rgb(
                    planes,
                    black=display[0],
                    white=display[1],
                    gamma=display[2],
                    brightness=display[3],
                    contrast=display[4],
                )
                output = io.BytesIO()
                Image.fromarray(rgb, "RGB").save(output, format="PNG")
                return output.getvalue()

            future = self._cache.request(key, produce, priority=0, generation=self._cache.generation)
            self._pending[slot] = future

    def _poll(self) -> None:
        if self._closed:
            return
        deadline = perf_counter() + 0.008
        processed = 0
        for slot, future in tuple(self._pending.items()):
            if processed >= 8 or perf_counter() >= deadline:
                break
            if not future.done():
                continue
            processed += 1
            self._pending.pop(slot, None)
            if future.cancelled():
                continue
            try:
                record = future.result()
                pixmap = QPixmap()
                if not pixmap.loadFromData(record.payload):
                    raise ValueError("CZI tile is not a valid image")
            except InterruptedError:
                continue
            except Exception as exc:
                self.status.setText(str(exc))
                continue
            level = slot[2]
            span = _TILE * (2**level)
            tile = QGraphicsPixmapItem(pixmap)
            tile.setPos(slot[0] * span, slot[1] * span)
            tile.setScale(2**level)
            tile.setZValue(-level)
            self.view.scene().addItem(tile)
            self._tiles[slot] = tile
            self._tiles.move_to_end(slot)
            retained = sum(
                item.pixmap().width() * item.pixmap().height() * max(1, item.pixmap().depth()) // 8
                for item in self._tiles.values()
            )
            while self._tiles and (len(self._tiles) > _TILE_ITEMS or retained > _TILE_BYTES):
                _key, oldest = self._tiles.popitem(last=False)
                self.view.scene().removeItem(oldest)
                retained -= oldest.pixmap().width() * oldest.pixmap().height() * max(1, oldest.pixmap().depth()) // 8
        if not self._pending:
            self._poll_timer.stop()
            if self.status.text() == "Загрузка…":
                self.status.setText("Готово")

    def set_selection(self, roi: tuple[int, int, int, int]) -> None:
        x, y, width, height = roi
        sx, sy, sw, sh = self._scene().bounds
        if width <= 0 or height <= 0 or x < sx or y < sy or x + width > sx + sw or y + height > sy + sh:
            raise ValueError("selection is outside CZI scene")
        self._selection = roi
        if self._selection_item is None:
            item = QGraphicsRectItem()
            item.setPen(QPen(QColor("#ffcc33"), 1, Qt.PenStyle.DashLine))
            item.setZValue(100)
            self.view.scene().addItem(item)
            self._selection_item = item
        self._selection_item.setRect(QRectF(x - sx, y - sy, width, height))
        pixel_x, pixel_y = self._scene().pixel_size_um
        if pixel_x is None or pixel_y is None:
            self.selection_status.setText(f"Область: {width} × {height} px · {width * height} px²")
        else:
            self.selection_status.setText(
                f"Область: {width} × {height} px · "
                f"{width * pixel_x:.1f} × {height * pixel_y:.1f} мкм · "
                f"{width * height * pixel_x * pixel_y:.2f} мкм²"
            )

    def _select_viewport_region(self, selection: QRectF) -> None:
        scene = self._scene()
        left = max(0, math.floor(selection.left()))
        top = max(0, math.floor(selection.top()))
        right = min(scene.bounds[2], math.ceil(selection.right()))
        bottom = min(scene.bounds[3], math.ceil(selection.bottom()))
        if right > left and bottom > top:
            self.set_selection((scene.bounds[0] + left, scene.bounds[1] + top, right - left, bottom - top))

    def _selected_roi(self) -> tuple[int, int, int, int]:
        return self._selection or self._scene().bounds

    def export_raw(self, destination: str | Path) -> None:
        import tifffile

        path = Path(destination)
        if path.suffix.lower() not in (".tif", ".tiff"):
            raise ValueError("raw CZI export requires TIFF")
        plane = {
            dim: box.value() for dim, box in (("Z", self.z_box), ("T", self.t_box)) if dim in self._scene().dimensions
        }
        if "C" in self._scene().dimensions:
            plane["C"] = self._visible_channels[0]
        data = self.source.read_roi(self._scene_index, self._selected_roi(), plane=plane)
        tifffile.imwrite(path, data, metadata={"axes": "YX" if data.ndim == 2 else "YXS"})

    def export_display(self, destination: str | Path) -> None:
        path = Path(destination)
        if path.suffix.lower() not in (".png", ".tif", ".tiff"):
            raise ValueError("display export requires PNG or TIFF")
        scene = self._scene()
        plane = {dim: box.value() for dim, box in (("Z", self.z_box), ("T", self.t_box)) if dim in scene.dimensions}
        planes = [
            self.source.read_roi(
                self._scene_index,
                self._selected_roi(),
                plane={**plane, **({"C": channel} if "C" in scene.dimensions else {})},
            )
            for channel in self._visible_channels
        ]
        rgb = _display_rgb(
            planes,
            black=self._black,
            white=self._white,
            gamma=self._gamma,
            brightness=self._brightness,
            contrast=self._contrast,
        )
        Image.fromarray(rgb, "RGB").save(path)

    def _choose_raw_export(self) -> None:
        path, _filter = QFileDialog.getSaveFileName(self, "Сохранить исходные данные", "", "TIFF (*.tif *.tiff)")
        if path:
            try:
                self.export_raw(path)
            except Exception as exc:
                QMessageBox.critical(self, "CZI", str(exc))

    def _choose_display_export(self) -> None:
        path, _filter = QFileDialog.getSaveFileName(
            self, "Сохранить изображение", "", "PNG (*.png);;TIFF (*.tif *.tiff)"
        )
        if path:
            try:
                self.export_display(path)
            except Exception as exc:
                QMessageBox.critical(self, "CZI", str(exc))

    def _show_metadata(self) -> None:
        from PyQt6.QtWidgets import QDialog, QPlainTextEdit

        dialog = QDialog(self)
        dialog.setWindowTitle("Метаданные CZI")
        dialog.resize(700, 500)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(dialog)
        text.setReadOnly(True)
        text.setPlainText(self.source.metadata_xml())
        layout.addWidget(text)
        dialog.exec()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if not self._closed:
            self._closed = True
            self._viewport_timer.stop()
            self._poll_timer.stop()
            self._cancellation.cancel()
            self._cache.close()
            self.source.close()
        super().closeEvent(event)


class CziViewerWindow(QMainWindow):
    """Tabbed local CZI viewer, usable without opening a Kraken project."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kraken — CZI")
        self.resize(1100, 760)
        self.tabs = QTabWidget(self)
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self.close_document)
        self.setCentralWidget(self.tabs)
        file_menu = self.menuBar().addMenu("Файл")
        file_menu.addAction("Открыть CZI…", self._choose_document)

    def _choose_document(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "Открыть CZI", "", "ZEISS CZI (*.czi)")
        if path:
            try:
                self.open_document(path)
            except Exception as exc:
                QMessageBox.critical(self, "CZI", str(exc))

    def open_document(self, path: str | Path) -> CziDocumentView:
        if self.tabs.count() >= _MAX_DOCUMENTS:
            raise RuntimeError(f"Можно открыть не более {_MAX_DOCUMENTS} CZI-документов одновременно")
        document = CziDocumentView(path, self.tabs)
        index = self.tabs.addTab(document, Path(path).name)
        self.tabs.setCurrentIndex(index)
        return document

    def close_document(self, index: int) -> None:
        document = self.tabs.widget(index)
        if document is None:
            return
        self.tabs.removeTab(index)
        document.close()
        document.deleteLater()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        while self.tabs.count():
            self.close_document(0)
        super().closeEvent(event)


__all__ = ["CziDocumentView", "CziViewerWindow"]
