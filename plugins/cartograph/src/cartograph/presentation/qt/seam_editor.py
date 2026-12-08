"""Pixel inspection of the selected seam, in the fixed frame's coordinate system."""

import math

import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QComboBox,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cartograph.domain.topology import four_neighborhood_edges
from cartograph.infrastructure.image_io import decode_image


def overlap_pixels(fixed, moving, delta, mode):
    """Sample the moving image at subpixel alignment, only inside the common area."""
    h, w = fixed.shape
    mh, mw = moving.shape
    x, y = max(0, math.ceil(delta.dx)), max(0, math.ceil(delta.dy))
    right = min(w, math.floor(delta.dx + mw - 1) + 1)
    bottom = min(h, math.floor(delta.dy + mh - 1) + 1)
    width, height = right - x, bottom - y
    if width <= 0 or height <= 0:
        return None
    a = fixed[y:bottom, x:right]
    center = (x - delta.dx + (width - 1) / 2, y - delta.dy + (height - 1) / 2)
    b = cv2.getRectSubPix(moving, (width, height), center)
    if mode == "alpha":
        return cv2.addWeighted(a, 0.5, b, 0.5, 0)
    if mode == "hard_seam":
        return b
    if mode == "difference":
        return cv2.absdiff(a, b)
    if mode == "feathered":
        xs = np.arange(x, right, dtype=np.float32)
        ys = np.arange(y, bottom, dtype=np.float32)

        def weights(xx, yy, w, h):
            distance = np.minimum(np.minimum(xx, w - 1 - xx)[None, :], np.minimum(yy, h - 1 - yy)[:, None])
            return np.clip(distance / 16, 0.05, 1)

        wa = weights(xs, ys, w, h)
        wb = weights(xs - delta.dx, ys - delta.dy, mw, mh)
        return np.rint((a * wa + b * wb) / (wa + wb)).astype(np.uint8)
    if mode == "sum":
        return cv2.add(a, b)
    if mode == "multiply":
        return cv2.multiply(a, b, scale=1 / 255)
    if mode == "xor":
        return cv2.bitwise_xor(a, b)
    if mode == "rb":
        return np.stack((a, np.zeros_like(a), b), axis=-1)
    raise ValueError(mode)


class SeamEditor(QWidget):
    stepRequested = pyqtSignal(object, object, int, int)
    undoRequested = pyqtSignal()
    navigate = pyqtSignal(int)

    def __init__(self, parent):
        super().__init__(parent)
        self.block = self.pair = None
        self.images = {}
        self.paths = {}
        layout = QVBoxLayout(self)
        self.info = QLabel()
        layout.addWidget(self.info)
        tools = QHBoxLayout()
        self.corners = QComboBox()
        self.corners.addItems(["Верхний левый", "Верхний правый", "Нижний левый", "Нижний правый"])
        self.corners.setCurrentIndex(3)
        self.corners.currentIndexChanged.connect(self.select_corner)
        self.seams = QComboBox()
        self.seams.currentIndexChanged.connect(self.select_seam)
        self.mode = QComboBox()
        for title, key in (
            ("Сложение", "sum"),
            ("Умножение", "multiply"),
            ("XOR", "xor"),
            ("Красный / синий", "rb"),
            ("Среднее 50/50", "alpha"),
            ("Жёсткий стык", "hard_seam"),
            ("Разность", "difference"),
            ("Плавный переход", "feathered"),
        ):
            self.mode.addItem(title, key)
        self.mode.setCurrentIndex(3)
        self.mode.setToolTip("Красный — первый кадр стыка, синий — второй")
        self.mode.currentIndexChanged.connect(self.render)
        for title, control in (("Угол", self.corners), ("Стык", self.seams), ("Наложение", self.mode)):
            tools.addWidget(QLabel(title))
            tools.addWidget(control)
            control.activated.connect(lambda: self.view.setFocus())
        tools.addStretch()
        layout.addLayout(tools)
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.fixed_frame = self.scene.addPixmap(QPixmap())
        self.moving_frame = self.scene.addPixmap(QPixmap())
        self.pixmap = self.scene.addPixmap(QPixmap())
        self.empty = QLabel("При этом сдвиге кадры не перекрываются")
        self.empty.hide()
        layout.addWidget(self.empty)
        layout.addWidget(self.view, 1)
        self.details = QLabel()
        self.neighbors = QLabel()
        layout.addWidget(self.details)
        layout.addWidget(self.neighbors)
        layout.addWidget(
            QLabel("Пробел — сменить стык · стрелки — 1 пкс · Ctrl+Z — отмена · PgDown/PgUp — следующая/предыдущая")
        )
        bar = QHBoxLayout()
        for title, action in (
            ("Кадры целиком", self.fit),
            ("К стыку", self.fit_overlap),
            ("1:1", self.view.resetTransform),
        ):
            button = QPushButton(title)
            button.clicked.connect(action)
            bar.addWidget(button)
        layout.addLayout(bar)
        for key, action in (
            ("Space", self.next_seam),
            ("Ctrl+Z", self.undoRequested.emit),
            ("PgDown", lambda: self.navigate.emit(1)),
            ("PgUp", lambda: self.navigate.emit(-1)),
        ):
            self.shortcut(key, action)
        for key, dx, dy in (("Left", -1, 0), ("Right", 1, 0), ("Up", 0, -1), ("Down", 0, 1)):
            self.shortcut(key, lambda dx=dx, dy=dy: self.step(dx, dy))

    def shortcut(self, key, action):
        shortcut = QShortcut(QKeySequence(key), self.view)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(action)

    def frames(self, paths):
        if paths != self.paths:
            self.images = {c: decode_image(p, cv2.IMREAD_GRAYSCALE) for c, p in paths.items()}
            self.paths = paths
        self.coords = sorted(paths)
        self.show()

    def prepare(self, paths, nominal):
        self.block = None
        self.frames(paths)
        self.nominal = nominal
        self.select_corner(self.corners.currentIndex())

    def open_block(self, block):
        self.frames(block.paths)
        self.block = block
        self.nominal = block.nominal
        self.neighbors.clear()
        self.select_corner(self.corners.currentIndex())

    def select_corner(self, index):
        if not self.images:
            return
        self.corner = self.coords[index]
        self.seams.blockSignals(True)
        self.seams.clear()
        for a, b in four_neighborhood_edges(set(self.coords)):
            if self.corner in (a, b):
                self.seams.addItem(f"{self.paths[a].stem} ↔ {self.paths[b].stem}", (a, b))
        self.seams.blockSignals(False)
        self.select_seam()

    def next_seam(self):
        if self.seams.count():
            self.seams.setCurrentIndex((self.seams.currentIndex() + 1) % self.seams.count())

    def select_seam(self):
        self.pair = self.seams.currentData()
        if self.pair:
            a, b = self.pair
            for item, coord in ((self.fixed_frame, a), (self.moving_frame, b)):
                pixels = self.images[coord]
                h, w = pixels.shape
                image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_Grayscale8)
                item.setPixmap(QPixmap.fromImage(image))
            self.update_positions()
            self.fit()
            self.view.setFocus()

    def update_positions(self):
        a, b = self.pair
        value = self.nominal[b].minus(self.nominal[a])
        source = "исходная раскладка"
        if self.block:
            edge = next(e for e in self.block.raw_graph.edges if (e.source, e.target) == self.pair)
            if self.pair in self.block.edits:
                value = self.block.edits[self.pair]
                source = "ручная правка"
            elif edge.result.is_usable:
                value = edge.measurement
                source = "автоматическое измерение"
        self.value = value
        self.render()
        c = self.coords[0]
        residual = self.block.closure() if self.block else None
        state = f"Δ {residual.magnitude:.2f} пкс" if residual else ("нет измерения" if self.block else "идёт измерение")
        self.info.setText(f"Четвёрка ({c.row}, {c.col}) · {state}")
        self.details.setText(f"ΔX {value.dx:+.2f} · ΔY {value.dy:+.2f} пкс · {source}")

    def render(self):
        if not self.pair:
            return
        a, b = self.pair
        self.moving_frame.setPos(self.value.dx, self.value.dy)
        self.scene.setSceneRect(self.fixed_frame.sceneBoundingRect().united(self.moving_frame.sceneBoundingRect()))
        data = overlap_pixels(self.images[a], self.images[b], self.value, self.mode.currentData())
        if data is None:
            self.pixmap.setPixmap(QPixmap())
            self.empty.setVisible(True)
            return
        self.empty.hide()
        fmt = QImage.Format.Format_RGB888 if data.ndim == 3 else QImage.Format.Format_Grayscale8
        img = QImage(data.data, data.shape[1], data.shape[0], data.strides[0], fmt)
        self.pixmap.setPixmap(QPixmap.fromImage(img))
        self.pixmap.setPos(max(0, math.ceil(self.value.dx)), max(0, math.ceil(self.value.dy)))

    def fit(self):
        if self.pair:
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def fit_overlap(self):
        if not self.pixmap.pixmap().isNull():
            self.view.fitInView(self.pixmap, Qt.AspectRatioMode.KeepAspectRatio)

    def step(self, dx, dy):
        if self.block and self.pair:
            sign = 1 if self.corner == self.pair[1] else -1
            self.stepRequested.emit(self.block.solution.center, self.pair, sign * dx, sign * dy)
