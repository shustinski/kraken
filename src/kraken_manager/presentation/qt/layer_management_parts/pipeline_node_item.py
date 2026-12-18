"""layer_management: pipeline node item."""
from __future__ import annotations
from .menu_profiling import profile_menu_open
from typing import TYPE_CHECKING
from typing import Callable
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPen
from PyQt6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsSceneMouseEvent,
    QGraphicsSimpleTextItem,
    QGraphicsTextItem,
    QApplication,
    QMenu,
)
from kraken_manager.domain.layer_board import (
    BoardNode,
    multi_selection_actions,
    parameter_lines,
    selection_kind,
)
from kraken_manager.presentation.qt.layer_management_parts.format_scalar import format_creation_date

FOOTER_LINE_HEIGHT = 16
SELECT_CIF_PREPARE_HINT = "Выберите данное действие с одного из блоков CIF"


def _provenance_footer(details: dict) -> str:
    """Single muted line «дд.мм.гггг · автор» shown at the bottom of a node.

    Falls back to the job event ``время`` when a node carries no explicit
    ``создан``. The author is dropped when unknown; the whole line disappears
    when neither a creation stamp nor an author is available.
    """
    stamp = details.get("создан") or details.get("время")
    date_text = format_creation_date(stamp)
    if not date_text:
        return ""
    author = str(details.get("автор") or "").strip()
    return f"{date_text} · {author}" if author else date_text


class PipelineNodeItem(QGraphicsRectItem):
    COLORS = {
        "source": "#4d738a",
        "binary": "#278b78",
        "vector": "#9a6324",
        "dataset": "#73559b",
        "model": "#9b4055",
        "job": "#4c5350",
        "blackbox": "#303430",
        "missing": "#303430",
        "karakal": "#3d718b",
        "confidence": "#3d718b",
        "stitching": "#73559b",
    }

    def __init__(
        self,
        node: PipelineNode,
        *,
        activate: Callable[[PipelineNode], None],
        request_action: Callable[[PipelineNode, str], None],
        request_properties: Callable[[PipelineNode], None],
        collapse: Callable[[], None] | None,
        action_availability: Callable[[str], tuple[bool, str]],
        position_changed: Callable[[], None],
        action_availability_factory: Callable[[], Callable[[str], tuple[bool, str]]] | None = None,
        request_selection_action: Callable[[tuple[PipelineNode, ...], str], None] | None = None,
        selected_nodes: Callable[[], tuple[PipelineNode, ...]] | None = None,
        lane_cif_count: int = 0,
    ) -> None:
        self._parameter_lines = _node_parameter_lines(node)
        footer_text = _provenance_footer(node.details)
        note = str(node.details.get("note") or "").strip()
        note_item = QGraphicsTextItem() if note else None
        note_height = 0.0
        if note_item is not None:
            note_item.setPlainText(note)
            note_item.setTextWidth(166)
            note_item.document().setDocumentMargin(0)
            note_height = note_item.boundingRect().height() + 8
        height = (
            72
            + note_height
            + 16 * len(self._parameter_lines)
            + (FOOTER_LINE_HEIGHT if footer_text else 0)
        )
        super().__init__(0, 0, 190, height)
        self.node = node
        self._press_screen_pos = None
        self._dragged = False
        self._activate = activate
        self._request_action = request_action
        self._request_properties = request_properties
        self._collapse = collapse
        self._action_availability = action_availability
        self._action_availability_factory = action_availability_factory
        self._position_changed = position_changed
        self._request_selection_action = request_selection_action
        self._selected_nodes = selected_nodes or (lambda: ())
        self._lane_cif_count = lane_cif_count
        self.setFlag(self.GraphicsItemFlag.ItemIsMovable, node.kind != "blackbox")
        self.setFlag(self.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(self.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        paint_kind = str(node.details.get("collapsed_kind") or node.kind)
        self.setBrush(QColor(self.COLORS.get(paint_kind, self.COLORS.get(node.kind, "#4c5350"))))
        active_cif = node.kind == "vector" and node.active
        border = "#67e8f9" if active_cif else "#f59e0b" if node.active else "#101210"
        pen = QPen(QColor(border), 4 if active_cif else 3 if node.active else 1.5)
        pen.setStyle(Qt.PenStyle.DashLine if node.kind == "missing" else Qt.PenStyle.SolidLine)
        self.setPen(pen)
        title = QGraphicsSimpleTextItem(node.title, self)
        title.setBrush(QColor("#f3f4f6"))
        title.setPos(12, 9)
        if note_item is not None:
            note_item.setParentItem(self)
            note_item.setDefaultTextColor(QColor("#f3f4f6"))
            note_item.setPos(12, 30)
        if node.subtitle:
            subtitle = QGraphicsSimpleTextItem(node.subtitle[:52], self)
            subtitle.setBrush(QColor("#cffafe" if active_cif else "#c3c8c3"))
            if active_cif:
                font = subtitle.font()
                font.setBold(True)
                subtitle.setFont(font)
            subtitle.setPos(12, 38 + note_height)
        for offset, line in enumerate(self._parameter_lines):
            parameter = QGraphicsSimpleTextItem(line[:42], self)
            parameter.setBrush(QColor("#e5e7eb"))
            parameter.setPos(12, 58 + note_height + offset * 16)
        if footer_text:
            footer = QGraphicsSimpleTextItem(footer_text[:42], self)
            footer.setBrush(QColor("#9ca3af"))
            footer_font = footer.font()
            footer_font.setPointSize(max(7, footer_font.pointSize() - 1))
            footer.setFont(footer_font)
            footer.setPos(12, height - FOOTER_LINE_HEIGHT - 2)
        visible = {"время", "автор", "программа", "прогресс", "ошибка", "создан"}
        self.setToolTip("\n".join(f"{key}: {value}" for key, value in node.details.items() if key in visible and value))
        port_color = QColor("#22d3ee" if node.kind in {"source", "binary"} else "#facc15")
        port_y = height / 2 - 5
        for x in (-5.0, 185.0):
            port = QGraphicsEllipseItem(x, port_y, 10.0, 10.0, self)
            port.setBrush(port_color)
            port.setPen(QPen(QColor("#111827"), 1.0))

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value):  # type: ignore[override]
        result = super().itemChange(change, value)
        if change is QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self._position_changed()
        return result

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # type: ignore[override]
        super().mousePressEvent(event)
        if event.button() is Qt.MouseButton.LeftButton:
            self._press_screen_pos = event.screenPos()
            self._dragged = False

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._press_screen_pos is not None:
            distance = (event.screenPos() - self._press_screen_pos).manhattanLength()
            self._dragged |= distance >= QApplication.startDragDistance()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        activate = (
            event.button() is Qt.MouseButton.LeftButton
            and self._press_screen_pos is not None
            and not self._dragged
            and not event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        )
        self._press_screen_pos = None
        super().mouseReleaseEvent(event)
        if activate:
            self._activate(self.node)

    def contextMenuEvent(self, event) -> None:  # type: ignore[override]
        with profile_menu_open("pipeline") as checkpoint:
            actions = {
                "source": (
                    ("Выдать работу…", "issue_work"),
                    ("Подготовить выборку в Contour", "prepare_dataset"),
                    ("Распознать готовой моделью", "recognize_external"),
                    ("Получить уверенность модели", "confidence"),
                    ("Получить CIF в Contour", "vectorize"),
                    ("Векторизовать на выбранных ПК…", "pool_vectorize"),
                    ("Распознать на выбранных ПК…", "pool_recognize"),
                ),
                "dataset": (
                    ("Выдать работу…", "issue_work"),
                    ("Изменить выборку", "edit_dataset"),
                    ("Обучить модель в NeuralImage", "train"),
                    ("Обучить на выбранном ПК…", "pool_train"),
                ),
                "model": (("Распознать исходники", "recognize"), ("Получить уверенность модели", "confidence"),
                          ("Распознать на выбранных ПК…", "pool_recognize"),
                          ("Получить уверенность на выбранных ПК…", "pool_confidence")),
                "binary": (("Получить CIF в Contour", "vectorize"),
                           ("Векторизовать на выбранных ПК…", "pool_vectorize")),
                "vector": (
                    ("Выдать работу…", "issue_work"),
                    ("Подготовить выборку в Contour", "prepare_dataset"),
                    ("Назначить слои для проверки", "assign_review_layers"),
                    ("Добавить CIF из внешнего источника…", "add_external_vector"),
                ),
                "missing": (("Добавить CIF из внешнего источника…", "add_external_vector"),),
                "stitching": (
                    ("Выдать работу…", "issue_work"),
                    ("Управление сшивкой…", "manage_stitching"),
                ),
            }.get(self.node.kind, ())
            if (
                self.node.kind in {"job", "operation"}
                and self.node.state not in {"", "succeeded", "cancelled", "failed"}
                and (self.node.details.get("job_id") or self.node.details.get("workflow_operation"))
            ):
                actions = (*actions, ("Продолжить выполнение", "continue_pipeline_step"))
            if not self.node.representation_id:
                actions = (*actions, ("Изменить заметку…", "edit_node_note"))
            if bool(self.node.details.get("deletable", False)):
                actions = (*actions, ("Удалить шаг из pipeline", "delete_pipeline_step"))
            if self.node.representation_id:
                lifecycle = (
                    ("Переименовать…", "rename_representation"),
                    ("Изменить заметку…", "edit_representation_note"),
                )
                if self.node.kind != "vector":
                    lifecycle += (
                        ("Деактивировать", "deactivate_representation")
                        if self.node.active
                        else ("Активировать", "activate_representation"),
                    )
                elif not self.node.active:
                    lifecycle += (("Сделать активным", "activate_representation"),)
                actions = (*actions, *lifecycle)
            if self._collapse is not None:
                actions = (*actions, ("Свернуть", "collapse_pipeline"))
            selected = self._selected_nodes()
            multi = None if self not in self.scene().selectedItems() else multi_selection_actions(
                tuple(
                    BoardNode(node.node_id, selection_kind(node.kind, node.subtitle), node.title)
                    for node in selected
                )
            )
            selection_menu = bool(multi)
            if selection_menu:
                actions = tuple((item.label, item.code) for item in multi)
            # Deletion of a representation lives at the very end of the menu,
            # under its own separator, and always as the single «Удалить» item.
            dangerous = (
                (("Удалить", "archive_representation"),)
                if self.node.representation_id and not selection_menu
                else ()
            )
            checkpoint("selection_and_actions")
            menu = QMenu()
            by_action = {}
            menu.setToolTipsVisible(True)
            action_availability = (
                self._action_availability_factory()
                if self._action_availability_factory is not None
                and any(
                    code not in {"collapse_pipeline", "edit_node_note"}
                    for _, code in (*actions, *dangerous)
                )
                else self._action_availability
            )
            checkpoint("permission_snapshot")

            def add_entry(label: str, code: str) -> None:
                menu_action = menu.addAction(label)
                checkpoint("action_setup")
                enabled, reason = (
                    (True, "")
                    if code in {"collapse_pipeline", "edit_node_note"}
                    else action_availability(code)
                )
                checkpoint(f"availability:{code}")
                if (
                    enabled
                    and code == "prepare_dataset"
                    and self.node.kind == "source"
                    and self._lane_cif_count >= 2
                ):
                    # With several CIF blocks the choice of the base CIF is
                    # ambiguous, so the operator must start from one of them.
                    enabled, reason = False, SELECT_CIF_PREPARE_HINT
                menu_action.setEnabled(enabled)
                if not enabled and reason.startswith("Недостаточно прав"):
                    menu_action.setVisible(False)
                if reason:
                    menu_action.setToolTip(reason)
                    menu_action.setStatusTip(reason)
                by_action[menu_action] = code

            for label, code in actions:
                add_entry(label, code)
            if dangerous:
                menu.addSeparator()
                for label, code in dangerous:
                    add_entry(label, code)
            if (actions or dangerous) and not selection_menu:
                menu.addSeparator()
            properties = None if selection_menu else menu.addAction("Свойства")
        chosen = menu.exec(event.screenPos())
        if properties is not None and chosen is properties:
            self._request_properties(self.node)
        elif chosen in by_action:
            code = by_action[chosen]
            if code == "collapse_pipeline" and self._collapse is not None:
                self._collapse()
            elif selection_menu and self._request_selection_action is not None:
                self._request_selection_action(selected, code)
            else:
                self._request_action(self.node, code)


def _node_parameter_lines(node: PipelineNode) -> tuple[str, ...]:
    stored = node.details.get("parameter_lines")
    if isinstance(stored, (list, tuple)) and stored:
        return tuple(str(line) for line in stored)
    parameters = node.details.get("параметры")
    capability = str(node.details.get("capability") or node.details.get("operation") or "")
    if node.kind not in {"job", "blackbox"}:
        capability = ""
    return parameter_lines(parameters if isinstance(parameters, dict) else None, capability=capability)

if TYPE_CHECKING:
    from kraken_manager.presentation.qt.layer_management_parts.format_scalar import PipelineNode
