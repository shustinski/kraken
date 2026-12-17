"""layer_management: layer manager dialog."""
from __future__ import annotations
from typing import TYPE_CHECKING
from typing import Callable
from PyQt6.QtCore import Qt, pyqtSignal
from kraken_core.settings import QSettings
from PyQt6.QtWidgets import (
    QDialog,
    QGridLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from kraken_manager.presentation.qt.models import LayerListItem

from kraken_manager.presentation.qt.layer_management_parts.archived_layers import ArchivedLayersGroup
from kraken_manager.presentation.qt.layer_management_parts.layer_order_list import LayerOrderList

from kraken_manager.presentation.qt.layer_management_parts.pipeline_graph_view import PipelineGraphView

class LayerManagerDialog(QDialog):
    addLayerRequested = pyqtSignal()
    layerSelected = pyqtSignal(str)
    orderChanged = pyqtSignal(object)
    nodeActionRequested = pyqtSignal(str, object, str)
    selectionActionRequested = pyqtSignal(str, object, str)
    layerActionRequested = pyqtSignal(str, str)
    restoreLayerRequested = pyqtSignal(str)
    nodePropertiesRequested = pyqtSignal(str, object)
    layerPropertiesRequested = pyqtSignal(str)

    def __init__(
        self,
        project_id: str,
        parent: QWidget | None = None,
        *,
        action_availability: Callable[[str], tuple[bool, str]] | None = None,
        action_availability_factory: Callable[[], Callable[[str], tuple[bool, str]]] | None = None,
    ) -> None:
        super().__init__(None, Qt.WindowType.Window)
        if parent is not None:
            parent.destroyed.connect(self.deleteLater)
        self.project_id = str(project_id)
        self._layers_loaded = False
        self._archived_items: list[LayerListItem] = []
        self.setObjectName("layerManagerDialog")
        self.setWindowTitle("Управление слоями")
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1180, 720)
        self.settings = QSettings("Kraken", "KrakenHub")
        splitter = QSplitter(self)
        splitter.setOrientation(Qt.Orientation.Horizontal)
        layer_panel = QWidget(splitter)
        layer_layout = QVBoxLayout(layer_panel)
        layer_layout.setContentsMargins(0, 0, 0, 0)
        self.layer_list = LayerOrderList(
            action_availability=action_availability,
            action_availability_factory=action_availability_factory,
        )
        self.add_layer_button = QPushButton("Добавить слой", layer_panel)
        self.add_layer_button.setObjectName("layerManagerAddLayer")
        self.add_layer_button.setToolTip("Создать слой из папки или подключить внешние каталоги")
        layer_layout.addWidget(self.layer_list, 1)
        self.archived_layers = ArchivedLayersGroup(
            layer_panel,
            action_availability=action_availability,
            action_availability_factory=action_availability_factory,
        )
        self.archived_layers.hide()
        layer_layout.addWidget(self.archived_layers)
        layer_layout.addWidget(self.add_layer_button)
        graph_panel = QWidget(splitter)
        graph_layout = QGridLayout(graph_panel)
        graph_layout.setContentsMargins(0, 0, 0, 0)
        self.graph = PipelineGraphView(
            self.settings,
            graph_panel,
            action_availability=action_availability,
            action_availability_factory=action_availability_factory,
        )
        graph_layout.addWidget(self.graph, 0, 0)
        overlay_layout = QVBoxLayout()
        scrollbar = self.graph.verticalScrollBar()
        scrollbar_width = scrollbar.sizeHint().width() if scrollbar is not None else 0
        overlay_layout.setContentsMargins(8, 8, 8 + self.graph.frameWidth() + scrollbar_width, 8)
        self.arrange_button = QPushButton("Расставить упорядоченно", graph_panel)
        self.arrange_button.setObjectName("layerManagerArrange")
        self.arrange_button.setToolTip("Заменить позиции видимых карточек автоматической расстановкой по связям")
        self.arrange_button.setEnabled(False)
        self.arrange_button.clicked.connect(self.graph.arrange_nodes)
        overlay_layout.addWidget(self.arrange_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.pipeline_status = QLabel(graph_panel)
        self.pipeline_status.setObjectName("layerManagerPipelineStatus")
        self.pipeline_status.setWordWrap(True)
        self.pipeline_status.setMaximumWidth(360)
        self.pipeline_status.setStyleSheet(
            "QLabel { background: rgba(15, 23, 42, 0.88); color: #93c5fd;"
            " border: 1px solid #334155; border-radius: 6px; padding: 4px 10px; }"
        )
        self.pipeline_status.hide()
        overlay_layout.addWidget(self.pipeline_status, alignment=Qt.AlignmentFlag.AlignRight)
        overlay_layout.addStretch()
        graph_layout.addLayout(overlay_layout, 0, 0)
        splitter.addWidget(layer_panel)
        splitter.addWidget(graph_panel)
        splitter.setSizes([270, 910])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(splitter)
        self.layer_list.layerSelected.connect(self.layerSelected)
        self.layer_list.orderChanged.connect(self.orderChanged)
        self.layer_list.layerActionRequested.connect(self.layerActionRequested)
        self.layer_list.layerPropertiesRequested.connect(self.layerPropertiesRequested)
        self.archived_layers.restoreRequested.connect(self.restoreLayerRequested)
        self.archived_layers.layerPropertiesRequested.connect(self.layerPropertiesRequested)
        self.add_layer_button.clicked.connect(self.addLayerRequested)
        self.graph.nodeActionRequested.connect(self._node_action)
        self.graph.selectionActionRequested.connect(self._selection_action)
        self.graph.nodePropertiesRequested.connect(self._node_properties)

    def set_layers(self, layers: list[LayerListItem], selected_id: str = "") -> None:
        self._layers_loaded = True
        self.layer_list.set_layers(layers, selected_id)
        if not self.selected_layer_id:
            from .format_scalar import LayerPipelineSnapshot

            self.set_pipeline(LayerPipelineSnapshot(self.project_id, ""))

    def set_archived_layers(self, layers: list[LayerListItem]) -> None:
        self._archived_items = list(layers)
        self.archived_layers.set_layers(list(layers))

    def select_layer(self, layer_id: str) -> None:
        previous = self.layer_list.blockSignals(True)
        try:
            self.layer_list.select_layer(layer_id)
        finally:
            self.layer_list.blockSignals(previous)

    @property
    def selected_layer_id(self) -> str:
        item = self.layer_list.currentItem()
        return "" if item is None else str(item.data(Qt.ItemDataRole.UserRole))

    def show_pipeline_loading(self, layer_id: str) -> None:
        from .format_scalar import LayerPipelineSnapshot

        current = self.graph._snapshot
        if current is None or current.layer_id != layer_id:
            self.set_pipeline(LayerPipelineSnapshot(self.project_id, layer_id))
        self.pipeline_status.setText("Загрузка истории обработки слоя…")
        self.pipeline_status.show()

    def set_pipeline(self, snapshot: LayerPipelineSnapshot) -> None:
        if (snapshot.project_id != self.project_id
                or (self._layers_loaded and snapshot.layer_id != self.selected_layer_id)):
            return
        self.graph.set_snapshot(snapshot)
        self.arrange_button.setEnabled(any(lane.nodes for lane in snapshot.lanes))
        self.pipeline_status.hide()

    def _node_action(self, node: PipelineNode, action: str) -> None:
        snapshot = self.graph._snapshot
        if snapshot is not None:
            self.nodeActionRequested.emit(snapshot.layer_id, node, action)

    def _selection_action(self, nodes: object, action: str) -> None:
        snapshot = self.graph._snapshot
        if snapshot is not None:
            self.selectionActionRequested.emit(snapshot.layer_id, nodes, action)

    def _node_properties(self, node: PipelineNode) -> None:
        snapshot = self.graph._snapshot
        if snapshot is not None:
            self.nodePropertiesRequested.emit(snapshot.layer_id, node)

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self.graph.save_layout()
        super().hideEvent(event)

if TYPE_CHECKING:
    from kraken_manager.presentation.qt.layer_management_parts.format_scalar import LayerPipelineSnapshot, PipelineNode
