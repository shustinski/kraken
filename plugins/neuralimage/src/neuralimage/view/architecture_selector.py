"""One architecture selector backed by the existing model catalog."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PyQt6.QtCore import QRectF, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from neuralimage.view.settings_panel_widgets import NoWheelComboBox


class ContextPreview(QWidget):
    """Schematic local patch inside full-frame context (not sampled coordinates)."""

    def __init__(self) -> None:
        super().__init__()
        self.local_size = (256, 256)
        self.context_size = (512, 512)
        self.setMinimumHeight(130)
        self.setMaximumHeight(150)

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        extent_x = max(self.context_size[0], self.local_size[0], 1)
        extent_y = max(self.context_size[1], self.local_size[1], 1)
        scale = min((self.width() - 24) / extent_x, (self.height() - 24) / extent_y)
        for size, color in ((self.context_size, "#5485c3"), (self.local_size, "#dd9645")):
            width, height = size[0] * scale, size[1] * scale
            rect = QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)
            painter.setPen(QPen(QColor(color), 2))
            fill = QColor(color)
            fill.setAlpha(28)
            painter.setBrush(fill)
            painter.drawRect(rect)
        painter.setPen(self.palette().text().color())
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, f"{self.local_size[0]} × {self.local_size[1]}")


class ArchitectureSelector(QWidget):
    model_selected = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.category = NoWheelComboBox()
        self.model = NoWheelComboBox()
        self.description = QLabel()
        self.description.setWordWrap(True)
        self._groups: dict[str, list[str]] = {}
        self._auxiliary: tuple[str, ...] = ()
        self._selected = ""
        self._russian = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.category)
        layout.addWidget(self.model)
        layout.addWidget(self.description)
        self.set_language(False)
        self.category.currentIndexChanged.connect(self._populate)
        self.model.currentIndexChanged.connect(self._select)

    def set_language(self, russian: bool) -> None:
        self._russian = russian
        previous = self.category.currentData() or "all"
        with QSignalBlocker(self.category):
            self.category.clear()
            labels = (
                ("Все архитектуры", "Основные", "Экспериментальные", "Устаревшие",
                 "С дополнительными выходами")
                if russian
                else ("All architectures", "Stable", "Experimental", "Legacy", "Auxiliary outputs")
            )
            keys = ("all", "stable", "experimental", "deprecated", "auxiliary")
            for key, label in zip(keys, labels):
                self.category.addItem(label, key)
            self.category.setCurrentIndex(max(0, self.category.findData(previous)))
        self.category.setToolTip(
            "Фильтр каталога; выбранная модель всегда видна"
            if russian
            else "Catalog filter; the selected model always remains visible"
        )
        self._populate()

    def set_catalog(
        self,
        groups: Mapping[str, Sequence[str]],
        selected: str,
        *,
        auxiliary_names: Sequence[str] = (),
    ) -> None:
        self._groups = {key: list(names) for key, names in groups.items()}
        self._auxiliary = tuple(dict.fromkeys(str(name) for name in auxiliary_names))
        self._selected = selected
        self._populate()

    def _populate(self, *_args: object) -> None:
        category = self.category.currentData() or "all"
        if category == "auxiliary":
            names = list(self._auxiliary)
        else:
            names = [
                name for key, group in self._groups.items() if category == "all" or key == category for name in group
            ]
        if self._selected and self._selected not in names:
            names.insert(0, self._selected)
        with QSignalBlocker(self.model):
            self.model.clear()
            for name in dict.fromkeys(names):
                self.model.addItem(name, name)
            self.model.setCurrentIndex(self.model.findData(self._selected))
        group = next((key for key, names in self._groups.items() if self._selected in names), "")
        labels = {
            "stable": ("Основная", "Stable"),
            "experimental": ("Экспериментальная", "Experimental"),
            "deprecated": ("Устаревшая", "Legacy"),
        }
        category_label = labels.get(group, ("Сохранённая модель", "Saved model"))[not self._russian]
        supports_auxiliary = self._selected in self._auxiliary
        auxiliary_mark = (" · доп. выходы" if self._russian else " · auxiliary outputs") if supports_auxiliary else ""
        self.description.setText(
            f"{self._selected} · {category_label}{auxiliary_mark}"
            if self._selected
            else ("Выберите архитектуру" if self._russian else "Select an architecture")
        )

    def _select(self, index: int) -> None:
        name = str(self.model.itemData(index) or "")
        if name:
            self._selected = name
            self.model_selected.emit(name)
            self._populate()
