"""The «By dirt zones» view of the error list: layer → frame → zone (or «outside») → errors.

Children are made when a node is opened, so a run of thousands of frames fills the tree at once;
a node shows at most ``ROW_LIMIT`` children and says how many more there are.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import QTreeWidget, QTreeWidgetItem, QWidget

from ..core.dirt_error_tree import ErrorEntry, FrameNode, LayerNode, ZoneNode

Translate = Callable[..., str]

ROW_LIMIT = 500
EMPTY_ZONE_COLOR = QColor(128, 138, 150)
_KIND = Qt.ItemDataRole.UserRole
_NODE = Qt.ItemDataRole.UserRole + 1
_PLACEHOLDER = "placeholder"


def error_click_payload(error: ErrorEntry, record_name: str, dirt_level: str = "") -> dict[str, object]:
    """The same dict the plain error list keeps on its rows (it opens the frame on this error)."""

    return {
        "record_key": error.record_key,
        "record_name": record_name,
        "cell_index": int(error.cell_index),
        "row": int(error.row),
        "col": int(error.col),
        "bbox": tuple(int(value) for value in error.bbox[:4]),
        "score": float(error.score),
        "status": error.status,
        "reasons": tuple(error.reasons),
        "error_type": error.error_type,
        "feature_cluster_id": None,
        "feature_cluster_label": "",
        "dirt_level": dirt_level,
    }


class DirtErrorTreeWidget(QTreeWidget):
    errorClicked = pyqtSignal(object)
    # record key, zone layer, DirtRegion
    zoneClicked = pyqtSignal(str, str, object)

    def __init__(self, translate: Translate, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._t = translate
        self._layer_titles: dict[str, str] = {}
        self._type_label: Callable[[str], str] = str
        self.setHeaderHidden(True)
        self.setColumnCount(1)
        self.setUniformRowHeights(True)
        self.setWordWrap(False)
        self.itemExpanded.connect(self._fill)
        self.itemClicked.connect(self._clicked)
        self.itemActivated.connect(self._clicked)

    def retranslate(self, translate: Translate) -> None:
        self._t = translate

    def set_note(self, text: str) -> None:
        """A line above the tree («updating…»); the tree shown stays as it is. Empty: no line."""

        self.setHeaderLabel(str(text or ""))
        self.setHeaderHidden(not text)

    def note(self) -> str:
        return "" if self.isHeaderHidden() else str(self.headerItem().text(0))

    def set_layers(
        self,
        layers: Sequence[LayerNode],
        *,
        layer_titles: dict[str, str] | None = None,
        type_label: Callable[[str], str] | None = None,
    ) -> None:
        """Show ``layers``; nodes that were open stay open."""

        self.set_note("")
        opened = self._opened_ids()
        self._layer_titles = dict(layer_titles or {})
        if type_label is not None:
            self._type_label = type_label
        self.setUpdatesEnabled(False)
        try:
            self.clear()
            for layer in layers:
                item = self._node_item(None, "layer", layer, self._layer_text(layer))
                self.addTopLevelItem(item)
            if not layers:
                self.addTopLevelItem(QTreeWidgetItem([self._t("dirt.tree.empty")]))
            self._reopen(opened)
        finally:
            self.setUpdatesEnabled(True)

    # Items --------------------------------------------------------------------------------------

    def _node_item(self, parent: QTreeWidgetItem | None, kind: str, node, text: str, *, lazy: bool = True) -> QTreeWidgetItem:
        item = QTreeWidgetItem([text])
        item.setData(0, _KIND, kind)
        item.setData(0, _NODE, node)
        if lazy:
            placeholder = QTreeWidgetItem(["…"])
            placeholder.setData(0, _KIND, _PLACEHOLDER)
            item.addChild(placeholder)
        if parent is not None:
            parent.addChild(item)
        return item

    def _layer_text(self, layer: LayerNode) -> str:
        return self._t("dirt.tree.layer", title=layer.title, frames=len(layer.frames), errors=layer.error_count)

    def _frame_text(self, frame: FrameNode) -> str:
        if not frame.dirt_known:
            state = self._t("dirt.tree.frame_unknown")
        elif frame.max_dirtiness <= 0:
            state = self._t("dirt.tree.frame_clean")
        else:
            state = self._t("dirt.tree.frame_max", max=int(round(frame.max_dirtiness * 100)))
        return self._t("dirt.tree.frame", name=frame.record_name, state=state, errors=frame.error_count)

    def _zone_text(self, zone: ZoneNode, layer: str) -> str:
        region = zone.zone.region
        text = self._t(
            "dirt.tree.zone",
            id=region.id,
            level=self._t(f"dirt.level.{region.level}"),
            dirtiness=int(round(float(region.dirtiness) * 100)),
            errors=len(zone.errors),
            weight=f"{float(zone.zone.weight):.1f}",
        )
        if zone.zone.layer != layer:
            text += f" · {self._layer_titles.get(zone.zone.layer, zone.zone.layer)}"
        return text

    def _error_text(self, error: ErrorEntry) -> str:
        return f"{self._type_label(error.error_type)} | score {float(error.score):.2f} | r{int(error.row)} c{int(error.col)}"

    def _fill(self, item: QTreeWidgetItem) -> None:
        if item.childCount() != 1 or item.child(0).data(0, _KIND) != _PLACEHOLDER:
            return
        item.takeChild(0)
        kind = item.data(0, _KIND)
        node = item.data(0, _NODE)
        layer_item = item
        while layer_item.parent() is not None:
            layer_item = layer_item.parent()
        layer_key = getattr(layer_item.data(0, _NODE), "layer", "")
        if kind == "layer":
            self._add_limited(item, node.frames, lambda frame: self._node_item(item, "frame", frame, self._frame_text(frame)))
        elif kind == "frame":
            for zone in node.zones:
                zone_item = self._node_item(item, "zone", (node, zone), self._zone_text(zone, layer_key), lazy=bool(zone.errors))
                if not zone.errors:
                    # A zone none of the filtered errors lies in: shown grey, still opens the frame.
                    zone_item.setForeground(0, QBrush(EMPTY_ZONE_COLOR))
            if node.outside:
                self._node_item(item, "outside", (node, node.outside), self._t("dirt.tree.outside", errors=len(node.outside)))
        elif kind in {"zone", "outside"}:
            frame, rest = node
            errors = rest.errors if kind == "zone" else rest
            level = str(rest.zone.region.level) if kind == "zone" else ""
            self._add_limited(
                item,
                errors,
                lambda error: self._error_item(item, frame, error, level),
            )

    def _add_limited(self, parent: QTreeWidgetItem, children: Sequence, make) -> None:
        for child in children[:ROW_LIMIT]:
            make(child)
        if len(children) > ROW_LIMIT:
            note = QTreeWidgetItem([self._t("dirt.tree.more", count=len(children) - ROW_LIMIT)])
            note.setData(0, _KIND, "more")
            note.setFlags(Qt.ItemFlag.ItemIsEnabled)
            parent.addChild(note)

    def _error_item(self, parent: QTreeWidgetItem, frame: FrameNode, error: ErrorEntry, level: str) -> QTreeWidgetItem:
        item = self._node_item(parent, "error", error_click_payload(error, frame.record_name, level), self._error_text(error), lazy=False)
        x, y, w, h = (int(value) for value in error.bbox[:4])
        item.setToolTip(0, f"{', '.join(error.reasons)} | bbox ({x}, {y}, {w}, {h})".lstrip(" |"))
        return item

    def _clicked(self, item: QTreeWidgetItem | None, _column: int = 0) -> None:
        if item is None:
            return
        kind = item.data(0, _KIND)
        node = item.data(0, _NODE)
        if kind == "error" and isinstance(node, dict):
            self.errorClicked.emit(dict(node))
        elif kind == "zone":
            frame, zone = node
            self.zoneClicked.emit(frame.record_key, zone.zone.layer, zone.zone.region)

    # Open nodes across refreshes -----------------------------------------------------------------

    @staticmethod
    def _item_id(item: QTreeWidgetItem) -> tuple | None:
        kind = item.data(0, _KIND)
        node = item.data(0, _NODE)
        if kind == "layer":
            return ("layer", node.layer)
        if kind == "frame":
            return ("frame", node.record_key)
        if kind == "zone":
            frame, zone = node
            return ("zone", frame.record_key, zone.zone.layer, int(zone.zone.region.id))
        if kind == "outside":
            return ("outside", node[0].record_key)
        return None

    def _walk(self, item: QTreeWidgetItem):
        yield item
        for index in range(item.childCount()):
            yield from self._walk(item.child(index))

    def _opened_ids(self) -> set[tuple]:
        opened: set[tuple] = set()
        for index in range(self.topLevelItemCount()):
            top = self.topLevelItem(index)
            prefix = self._item_id(top)
            for item in self._walk(top):
                if item.isExpanded():
                    item_id = self._item_id(item)
                    if item_id is not None:
                        opened.add((prefix, item_id))
        return opened

    def _reopen(self, opened: set[tuple]) -> None:
        if not opened:
            return
        for index in range(self.topLevelItemCount()):
            top = self.topLevelItem(index)
            prefix = self._item_id(top)
            pending = [top]
            while pending:
                item = pending.pop()
                if (prefix, self._item_id(item)) in opened:
                    item.setExpanded(True)
                    pending.extend(item.child(i) for i in range(item.childCount()))
