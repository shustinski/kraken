"""layer_management: collapsible group listing archived layers with restore."""
from __future__ import annotations
from typing import Callable
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QToolButton,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from kraken_manager.presentation.qt.models import LayerListItem


class ArchivedLayerList(QListWidget):
    restoreRequested = pyqtSignal(str)
    layerPropertiesRequested = pyqtSignal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        action_availability: Callable[[str], tuple[bool, str]] | None = None,
        action_availability_factory: Callable[[], Callable[[str], tuple[bool, str]]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._action_availability = action_availability or (lambda _action: (True, ""))
        self._action_availability_factory = action_availability_factory
        self.setObjectName("layerManagerArchivedList")
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)

    def set_layers(self, layers: list[LayerListItem]) -> None:
        self.clear()
        for layer in layers:
            item = QListWidgetItem(layer.name)
            item.setData(Qt.ItemDataRole.UserRole, layer.layer_id)
            item.setToolTip(f"Причина архивации: {layer.archive_reason}" if layer.archive_reason else "")
            item.setForeground(QColor(layer.color))
            self.addItem(item)

    def _context_menu(self, position) -> None:
        item = self.itemAt(position)
        if item is None:
            return
        self.setCurrentItem(item)
        layer_id = str(item.data(Qt.ItemDataRole.UserRole))
        menu = QMenu(self)
        restore = menu.addAction("Восстановить…")
        menu.addSeparator()
        properties = menu.addAction("Свойства")
        action_availability = (
            self._action_availability_factory()
            if self._action_availability_factory is not None
            else self._action_availability
        )
        enabled, reason = action_availability("restore_layer")
        restore.setEnabled(enabled)
        if not enabled and reason.startswith("Недостаточно прав"):
            restore.setVisible(False)
        if reason:
            restore.setToolTip(reason)
            restore.setStatusTip(reason)
        selected = menu.exec(self.viewport().mapToGlobal(position))
        if selected is properties:
            self.layerPropertiesRequested.emit(layer_id)
        elif selected is restore:
            self.restoreRequested.emit(layer_id)


class ArchivedLayersGroup(QWidget):
    restoreRequested = pyqtSignal(str)
    layerPropertiesRequested = pyqtSignal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        action_availability: Callable[[str], tuple[bool, str]] | None = None,
        action_availability_factory: Callable[[], Callable[[str], tuple[bool, str]]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.header = QToolButton(self)
        self.header.setObjectName("layerManagerArchivedHeader")
        self.header.setCheckable(True)
        self.header.setChecked(False)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setArrowType(Qt.ArrowType.RightArrow)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.setAccessibleName("Архивированные слои")
        self.header.setText("Архивированные (0)")
        self.list = ArchivedLayerList(
            self,
            action_availability=action_availability,
            action_availability_factory=action_availability_factory,
        )
        self.list.setMaximumHeight(160)
        self.list.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.header)
        layout.addWidget(self.list)
        self.header.toggled.connect(self._on_toggled)
        self.list.restoreRequested.connect(self.restoreRequested)
        self.list.layerPropertiesRequested.connect(self.layerPropertiesRequested)

    def _on_toggled(self, expanded: bool) -> None:
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.list.setVisible(expanded)

    def set_layers(self, layers: list[LayerListItem]) -> None:
        self.list.set_layers(layers)
        self.header.setText(f"Архивированные ({len(layers)})")
        self.setVisible(bool(layers))
        if not layers:
            self.header.setChecked(False)
