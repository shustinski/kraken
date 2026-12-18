"""layer_management: pipeline graph view."""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Callable
from PyQt6.QtCore import QPointF, QRectF, QTimer, Qt, pyqtSignal
from kraken_core.settings import QSettings
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsPathItem,
    QGraphicsView,
    QInputDialog,
    QWidget,
)

from kraken_manager.domain.layer_board import BoardNode, collapsed_block_title, parameter_lines
from kraken_manager.presentation.qt.layer_management_parts.format_scalar import PipelineNode

from kraken_manager.presentation.qt.layer_management_parts.pipeline_node_item import PipelineNodeItem

from kraken_manager.presentation.qt.layer_management_parts.pipeline_scene import PipelineScene

class PipelineGraphView(QGraphicsView):
    nodeActionRequested = pyqtSignal(object, str)
    selectionActionRequested = pyqtSignal(object, str)
    nodePropertiesRequested = pyqtSignal(object)

    def __init__(
        self,
        settings: QSettings,
        parent: QWidget | None = None,
        *,
        action_availability: Callable[[str], tuple[bool, str]] | None = None,
        action_availability_factory: Callable[[], Callable[[str], tuple[bool, str]]] | None = None,
    ) -> None:
        self.graph_scene = PipelineScene()
        super().__init__(self.graph_scene, parent)
        self.setObjectName("layerPipelineGraph")
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setRubberBandSelectionMode(Qt.ItemSelectionMode.IntersectsItemShape)
        self._panning = False
        self._pan_position = QPointF()
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._settings = settings
        self._action_availability = action_availability or (lambda _action: (True, ""))
        self._action_availability_factory = action_availability_factory
        self._snapshot: LayerPipelineSnapshot | None = None
        self._expanded_lane_id = ""
        self._items: dict[str, PipelineNodeItem] = {}
        self._laid_out_positions: dict[str, QPointF] = {}
        self._edges: list[tuple[QGraphicsPathItem, PipelineNodeItem, PipelineNodeItem]] = []
        self._focused_node_id = ""
        self._pending_activation = ""
        self._click_timer = QTimer(self)
        self._click_timer.setSingleShot(True)
        self._click_timer.timeout.connect(self._activate_pending_node)

    def apply_kraken_scene_theme(self) -> None:
        self.viewport().update()

    def set_snapshot(self, snapshot: LayerPipelineSnapshot) -> None:
        self.save_layout()
        if self._snapshot and (self._snapshot.project_id, self._snapshot.layer_id) != (
            snapshot.project_id, snapshot.layer_id,
        ):
            self._focused_node_id = ""
            self._click_timer.stop()
        self._snapshot = snapshot
        self._expanded_lane_id = str(
            self._settings.value(self._key("expanded-lane"), "", type=str)
        )
        if self._expanded_lane_id not in {lane.lane_id for lane in snapshot.lanes}:
            self._expanded_lane_id = ""
        self._rebuild()

    def _key(self, suffix: str) -> str:
        snap = self._snapshot
        return f"layer-manager/{snap.project_id}/{snap.layer_id}/{suffix}" if snap else f"layer-manager/{suffix}"

    def _rebuild(self) -> None:
        self.graph_scene.clear()
        self._items.clear()
        self._laid_out_positions.clear()
        self._edges.clear()
        snapshot = self._snapshot
        if snapshot is None:
            return
        lane_items: list[list[PipelineNodeItem]] = []
        edges: list[tuple[str, str]] = []
        for lane in snapshot.lanes:
            visible_nodes = list(lane.nodes)
            visible_edges = list(lane.edges)
            # A source card offers «Подготовить выборку в Contour» itself only
            # while its lane has at most one CIF block; with more, the operator
            # must pick the base CIF from one of those blocks.
            lane_cif_count = sum(1 for node in lane.nodes if node.kind == "vector")
            internal_nodes = [
                node
                for node in lane.nodes
                if node.kind not in {"source", "vector", "missing"}
            ]
            internal_ids = {node.node_id for node in internal_nodes}
            is_expanded = lane.lane_id == self._expanded_lane_id
            blackbox = _collapsed_node(lane.lane_id, internal_nodes)
            if internal_nodes and not is_expanded:
                sources = [node for node in lane.nodes if node.kind == "source"]
                vectors = [node for node in lane.nodes if node.kind in {"vector", "missing"}]
                visible_nodes = [*sources, blackbox, *vectors]
                visible_edges = []
                if sources:
                    visible_edges.append((sources[0].node_id, blackbox.node_id))
                for vector in vectors:
                    visible_edges.append((blackbox.node_id, vector.node_id))
            items: list[PipelineNodeItem] = []
            for node in visible_nodes:
                if not node.representation_id:
                    note = str(self._settings.value(self._key(f"note/{node.node_id}"), "") or "")
                    node = replace(node, details={**node.details, "note": note})
                belongs_to_expanded_box = is_expanded and node.node_id in internal_ids
                item = PipelineNodeItem(
                    node,
                    activate=self._schedule_activation,
                    request_action=self._request_node_action,
                    request_selection_action=lambda nodes, action: self.selectionActionRequested.emit(nodes, action),
                    selected_nodes=self._selected_nodes,
                    request_properties=lambda value: self.nodePropertiesRequested.emit(value),
                    collapse=(
                        (lambda lane_id=lane.lane_id: self.collapse_lane(lane_id))
                        if belongs_to_expanded_box
                        else None
                    ),
                    action_availability=self._action_availability,
                    action_availability_factory=self._action_availability_factory,
                    position_changed=self._update_edges,
                    lane_cif_count=lane_cif_count,
                )
                self.graph_scene.addItem(item)
                self._items[node.node_id] = item
                items.append(item)
            if items:
                lane_items.append(items)
            edges.extend(visible_edges)
        self._place_nodes(lane_items, edges)
        for source_id, target_id in edges:
            source, target = self._items.get(source_id), self._items.get(target_id)
            if source is None or target is None:
                continue
            edge = QGraphicsPathItem()
            edge.setPen(QPen(QColor("#9ca39c"), 2))
            edge.setZValue(-1)
            self.graph_scene.addItem(edge)
            self._edges.append((edge, source, target))
        self._update_edges()
        self._update_scene_rect()
        self._focus_node(self._items.get(self._focused_node_id))

    def _place_nodes(
        self,
        lanes: list[list[PipelineNodeItem]],
        edges: list[tuple[str, str]],
    ) -> None:
        ranks = dict.fromkeys(self._items, 0)
        parents: dict[str, list[str]] = defaultdict(list)
        children: dict[str, list[str]] = defaultdict(list)
        for source, target in edges:
            if source in ranks and target in ranks:
                parents[target].append(source)
                children[source].append(target)
        incoming = {node: len(parents[node]) for node in ranks}
        ready = deque(node for node, count in incoming.items() if count == 0)
        while incoming:
            # Reusing an older result can create a cycle in the board. Start
            # it at the node closest to an already placed input.
            source = ready.popleft() if ready else max(incoming, key=lambda node: (ranks[node], -incoming[node]))
            del incoming[source]
            for target in children[source]:
                if target not in incoming:
                    continue
                ranks[target] = max(ranks[target], ranks[source] + 1)
                incoming[target] -= 1
                if incoming[target] == 0:
                    ready.append(target)

        positions: dict[str, QPointF] = {}
        row_centers: dict[str, float] = {}
        lane_top = 30.0
        gap = 28.0
        for items in lanes:
            columns: dict[int, list[PipelineNodeItem]] = defaultdict(list)
            for item in items:
                columns[ranks[item.node.node_id]].append(item)
            heights = {
                rank: sum(item.boundingRect().height() for item in column) + gap * (len(column) - 1)
                for rank, column in columns.items()
            }
            lane_height = max(heights.values())

            def parent_center(item: PipelineNodeItem) -> float:
                centers = [row_centers[key] for key in parents[item.node.node_id] if key in row_centers]
                return sum(centers) / len(centers) if centers else lane_top + lane_height / 2

            for rank, column in sorted(columns.items()):
                y = lane_top + (lane_height - heights[rank]) / 2
                for item in sorted(column, key=parent_center):
                    node_id = item.node.node_id
                    height = item.boundingRect().height()
                    positions[node_id] = QPointF(35 + rank * 245, y)
                    row_centers[node_id] = y + height / 2
                    y += height + gap
            lane_top += lane_height + 80

        # A card the operator placed keeps its spot; every other card takes the
        # grid position. Cards are dropped in board order and each one becomes a
        # barrier for the next, so a changed pipeline (a step added or removed,
        # a lane collapsed, a different active CIF) can never leave two cards
        # stacked on top of each other, even when their stored positions overlap.
        saved_positions: dict[str, QPointF] = {}
        for node_id in list(positions):
            saved = self._settings.value(self._key(f"node/{node_id}"))
            if isinstance(saved, QPointF):
                saved_positions[node_id] = saved
                del positions[node_id]
        obstacles: list[QRectF] = []
        for node_id, item in self._items.items():
            position = saved_positions[node_id] if node_id in saved_positions else positions.get(node_id)
            if position is None:
                continue
            bounds = item.boundingRect().translated(position)
            while overlapping := [obstacle.bottom() for obstacle in obstacles if obstacle.intersects(bounds)]:
                bounds.moveTop(max(overlapping) + gap)
            item.setPos(bounds.topLeft() - item.boundingRect().topLeft())
            obstacles.append(item.sceneBoundingRect())
        self._laid_out_positions = {node_id: item.pos() for node_id, item in self._items.items()}

    def arrange_nodes(self) -> None:
        for node_id in self._items:
            self._settings.remove(self._key(f"node/{node_id}"))
        self._rebuild()
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            if bar is not None:
                bar.setValue(bar.minimum())

    def _schedule_activation(self, node: PipelineNode) -> None:
        if node.kind == "blackbox":
            # A single click expands a collapsed lane; wait for Qt to tell a
            # single click apart from a double click on the same card.
            self._pending_activation = node.node_id
            self._click_timer.start(QApplication.doubleClickInterval())
            return
        item = self._items.get(node.node_id)
        if item is not None:
            # A click only inspects the block. The active representation is a
            # property of the layer, so it must not depend on which node was
            # clicked; activating a representation stays in the card's menu.
            self._focus_node(item)

    def _activate_pending_node(self) -> None:
        item = self._items.get(self._pending_activation)
        if item is not None and item.node.kind == "blackbox":
            self.expand_lane(item.node.node_id.removesuffix(":blackbox"))

    def _focus_node(self, item: PipelineNodeItem | None) -> None:
        self._focused_node_id = item.node.node_id if item is not None else ""
        highlighted = set()
        highlighted_edges = set()
        if item is not None:
            self.graph_scene.clearSelection()
            item.setSelected(True)
            for downstream in (False, True):
                neighbors: dict[PipelineNodeItem, list[tuple[PipelineNodeItem, QGraphicsPathItem]]] = {}
                for edge, source, target in self._edges:
                    origin, destination = (source, target) if downstream else (target, source)
                    neighbors.setdefault(origin, []).append((destination, edge))
                visited = {item}
                pending = [item]
                while pending:
                    for destination, edge in neighbors.get(pending.pop(), ()):
                        highlighted_edges.add(edge)
                        if destination not in visited:
                            visited.add(destination)
                            pending.append(destination)
                highlighted.update(visited)
        for node in self._items.values():
            node.setOpacity(1.0 if item is None or node in highlighted else 0.25)
        for edge, _, _ in self._edges:
            edge.setOpacity(1.0 if item is None or edge in highlighted_edges else 0.18)

    def _node_at(self, event) -> PipelineNodeItem | None:
        item = self.itemAt(event.position().toPoint())
        while item is not None and not isinstance(item, PipelineNodeItem):
            item = item.parentItem()
        return item

    def _update_scene_rect(self) -> None:
        bounds = self.graph_scene.itemsBoundingRect().adjusted(-80, -80, 120, 120)
        visible = self.mapToScene(self.viewport().rect()).boundingRect()
        pad_x = max(0.0, (visible.width() + 160 - bounds.width()) / 2)
        pad_y = max(0.0, (visible.height() + 160 - bounds.height()) / 2)
        self.graph_scene.setSceneRect(bounds.adjusted(-pad_x, -pad_y, pad_x, pad_y))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._items:
            self._update_scene_rect()

    def _request_node_action(self, node: PipelineNode, action: str) -> None:
        if action != "edit_node_note":
            self.nodeActionRequested.emit(node, action)
            return
        value, accepted = QInputDialog.getMultiLineText(
            self, "Заметка блока", "Заметка:", text=str(node.details.get("note") or "")
        )
        if accepted:
            self.save_layout()
            self._settings.setValue(self._key(f"note/{node.node_id}"), value.strip())
            self._rebuild()

    def _update_edges(self) -> None:
        for edge, source, target in self._edges:
            source_rect = source.sceneBoundingRect()
            target_rect = target.sceneBoundingRect()
            start = QPointF(source_rect.right(), source_rect.center().y())
            end = QPointF(target_rect.left(), target_rect.center().y())
            bend = max(60.0, abs(end.x() - start.x()) * 0.45)
            path = QPainterPath(start)
            path.cubicTo(start.x() + bend, start.y(), end.x() - bend, end.y(), end.x(), end.y())
            edge.setPath(path)

    def expand_lane(self, lane_id: str) -> None:
        self.save_layout()
        self._expanded_lane_id = str(lane_id)
        self._settings.setValue(self._key("expanded-lane"), self._expanded_lane_id)
        self._rebuild()

    def collapse_lane(self, lane_id: str) -> None:
        if self._expanded_lane_id != str(lane_id):
            return
        self.save_layout()
        self._expanded_lane_id = ""
        self._settings.remove(self._key("expanded-lane"))
        self._rebuild()

    def save_layout(self) -> None:
        for identifier, item in self._items.items():
            position = item.pos()
            if position != self._laid_out_positions.get(identifier):
                self._settings.setValue(self._key(f"node/{identifier}"), position)
                self._laid_out_positions[identifier] = position

    def _selected_nodes(self) -> tuple[PipelineNode, ...]:
        return tuple(
            item.node
            for item in self.graph_scene.selectedItems()
            if isinstance(item, PipelineNodeItem)
        )

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() is Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_position = event.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._focused_node_id and self._node_at(event) is None:
            self._focus_node(None)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            item = self._node_at(event)
            if item is not None:
                self._click_timer.stop()
                self._focus_node(item)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._panning:
            delta = event.position() - self._pan_position
            self._pan_position = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() is Qt.MouseButton.MiddleButton and self._panning:
            self._panning = False
            self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)
        self.save_layout()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        angle = event.angleDelta()
        pixels = event.pixelDelta()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = angle.y() or pixels.y()
            if delta:
                factor = 1.15 if delta > 0 else 1 / 1.15
                self.scale(factor, factor)
                self._update_scene_rect()
        else:
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if shift or pixels.x() or angle.x():
                bar = self.horizontalScrollBar()
                pixel_delta, angle_delta = pixels.x() or pixels.y(), angle.x() or angle.y()
            else:
                bar = self.verticalScrollBar()
                pixel_delta, angle_delta = pixels.y(), angle.y()
            distance = pixel_delta or round(angle_delta * QApplication.wheelScrollLines() * bar.singleStep() / 120)
            bar.setValue(bar.value() - distance)
        event.accept()

def _collapsed_node(lane_id: str, internal_nodes: list[PipelineNode]) -> PipelineNode:
    described = tuple(
        BoardNode(
            node.node_id,
            node.kind,
            node.title,
            capability=str(node.details.get("capability") or node.details.get("operation") or ""),
            parameters=node.details.get("параметры") if isinstance(node.details.get("параметры"), dict) else None,
        )
        for node in internal_nodes
    )
    primary = next(
        (
            node
            for node in internal_nodes
            if str(node.details.get("capability") or "") == "frames.dataset.prepare.v1"
            or str(node.details.get("operation") or "") == "frames.dataset.prepare.v1"
        ),
        internal_nodes[-1] if internal_nodes else None,
    )
    details = {} if primary is None else dict(primary.details)
    if primary is not None:
        details["collapsed_kind"] = primary.kind
        capability = str(details.get("capability") or details.get("operation") or "")
        parameters = details.get("параметры") if isinstance(details.get("параметры"), dict) else None
        lines = parameter_lines(parameters, capability=capability)
        if lines:
            details["parameter_lines"] = lines
    return PipelineNode(
        f"{lane_id}:blackbox",
        collapsed_block_title(described),
        "blackbox",
        "Нажмите, чтобы раскрыть",
        details=details,
        grouped_nodes=tuple(internal_nodes),
    )


if TYPE_CHECKING:
    from kraken_manager.presentation.qt.layer_management_parts.format_scalar import LayerPipelineSnapshot
