"""Show the people who granted the project's current role assignments."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from heapq import heappop, heappush

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPalette, QPen, QPolygonF, QShowEvent
from PyQt6.QtWidgets import (
    QGraphicsLineItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSceneMouseEvent,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QWidget,
)

from kraken_manager.domain.identity import ProjectRole
from kraken_manager.domain.roles import CATALOG

_Select = Callable[[str, ProjectRole | None], None]
ROLE_COLORS = {
    "admin": "#9b4055",
    "maintainer": "#9a6324",
    "elementer": "#73559b",
    "corrector": "#4d738a",
    "sewer": "#278b78",
    "viewer": "#4c5350",
}


class _Card(QGraphicsRectItem):
    def __init__(
        self,
        name: str,
        subtitle: str,
        palette: QPalette,
        select: Callable[[], None] | None,
        *,
        accent: QColor,
        creator: bool = False,
    ) -> None:
        super().__init__()
        self._select = select
        self.setFlag(self.GraphicsItemFlag.ItemIsSelectable, select is not None)
        self.setToolTip(f"{name}\n{subtitle}")
        self.setBrush(palette.brush(QPalette.ColorRole.Base))
        self.setPen(QPen(accent, 2.5) if creator else QPen(palette.color(QPalette.ColorRole.Mid), 1.5))
        y = 7.0
        width = 200.0
        for value, bold in ((name, True), (subtitle, False)):
            label = QGraphicsSimpleTextItem(self)
            font = label.font()
            font.setBold(bold)
            label.setFont(font)
            label.setText(QFontMetrics(font).elidedText(value, Qt.TextElideMode.ElideRight, 300))
            label.setBrush(palette.brush(QPalette.ColorRole.Text))
            label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            label.setPos(12, y)
            y += label.boundingRect().height() + 2
            width = max(width, label.boundingRect().width() + 24)
        self.setRect(0, 0, width, y + 5)
        strip = QGraphicsLineItem(3, 3, 3, self.rect().height() - 3, self)
        strip.setPen(QPen(accent, 5))
        strip.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        super().mousePressEvent(event)
        if self._select is not None and event.button() == Qt.MouseButton.LeftButton:
            self._select()


class AssignmentGraphView(QGraphicsView):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._cards: dict[tuple[str, ProjectRole | None], _Card] = {}
        self._pending_initial_scroll = False

    def rebuild(
        self,
        assignments: Iterable[tuple[str, ProjectRole, str | None]],
        names: Mapping[str, str],
        creator_id: str | None,
        on_select: _Select,
    ) -> None:
        scene = self.scene()
        self._cards.clear()
        scene.clear()
        held: dict[str, dict[ProjectRole, str | None]] = defaultdict(dict)
        for person, role, grantor in assignments:
            held[person][role] = grantor

        visible: dict[str, list[ProjectRole]] = {}
        recipients: dict[str, set[str]] = defaultdict(set)
        people = set(held)
        has_parent: set[str] = set()
        for person, roles in held.items():
            implied = {child for role in roles for child in CATALOG.closure({role.value}) if child != role}
            visible[person] = [role for role in ProjectRole if role in roles and role not in implied]
            if person == creator_id:
                continue
            for role in visible[person]:
                grantor = roles[role]
                if grantor is not None:
                    recipients[grantor].add(person)
                    people.add(grantor)
                    if person != grantor:
                        has_parent.add(person)

        def by_name(person: str) -> tuple[str, str]:
            return names.get(person, person).casefold(), person

        roots = ([creator_id] if creator_id else []) + sorted(people - has_parent, key=by_name)
        seen: set[str] = set()
        origins: dict[str, QPointF] = {}
        targets: dict[str, list[QPointF]] = defaultdict(list)
        y = 0.0
        # A closed cycle can have no root. The final pass visits those components too.
        for root in [*roots, *sorted(people, key=by_name)]:
            queue = deque([(root, 0)])
            while queue:
                person, depth = queue.popleft()
                if person in seen:
                    continue
                seen.add(person)
                queue.extend((child, depth + 1) for child in sorted(recipients.get(person, ()), key=by_name))
                name = names.get(person, person)
                roles = visible.get(person, [])
                x = min(depth, 4) * 32.0
                if person == creator_id or not roles:
                    role = roles[0] if roles else None
                    is_creator = person == creator_id
                    caption = "Создатель проекта" if is_creator else "Назначил роль"
                    card = _Card(
                        name,
                        caption,
                        self.palette(),
                        (lambda p=person, r=role: on_select(p, r)) if is_creator else None,
                        accent=QColor("#b28a30") if is_creator else self.palette().mid().color(),
                        creator=is_creator,
                    )
                    scene.addItem(card)
                    card.setPos(x, y)
                    origins[person] = QPointF(x, y + card.rect().height() * 0.75)
                    if is_creator:
                        for key in (None, *held.get(person, {})):
                            self._cards[person, key] = card
                    y += card.rect().height() + 18
                    continue

                if len(roles) > 1 and person in recipients:
                    # The recorded grantor is a person. An assignment doesn't identify
                    # which of their parallel roles they used to grant access.
                    label = scene.addSimpleText(f"Назначил роли: {name}")
                    label.setBrush(self.palette().brush(QPalette.ColorRole.Text))
                    label.setPos(x, y)
                    origins[person] = QPointF(x, y + label.boundingRect().height() / 2)
                    y += label.boundingRect().height() + 5
                    x += 14
                for role in roles:
                    grantor = held[person][role]
                    card = _Card(
                        name,
                        CATALOG.roles[role.value].title,
                        self.palette(),
                        lambda p=person, r=role: on_select(p, r),
                        accent=QColor(ROLE_COLORS[role.value]),
                    )
                    scene.addItem(card)
                    card.setPos(x, y)
                    for contained in CATALOG.closure({role.value}):
                        if contained in held[person]:
                            self._cards.setdefault((person, ProjectRole(contained)), card)
                    height = card.rect().height()
                    if grantor is not None:
                        targets[grantor].append(QPointF(x, y + height / 2))
                        card.setToolTip(f"{card.toolTip()}\nНазначил: {names.get(grantor, grantor)}")
                    else:
                        card.setToolTip(f"{card.toolTip()}\nКто назначил роль, неизвестно")
                    origins.setdefault(person, QPointF(x, y + height * 0.80))
                    y += height + 8
                y += 10

        self._draw_arrows(origins, targets)
        if not seen:
            scene.addSimpleText("Нет назначений ролей").setBrush(self.palette().brush(QPalette.ColorRole.Text))
        scene.setSceneRect(scene.itemsBoundingRect().adjusted(-16, -16, 16, 16))
        self._pending_initial_scroll = not self.isVisible()
        self._scroll_to_top()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._pending_initial_scroll:
            self._pending_initial_scroll = False
            self._scroll_to_top()
            selected = self.scene().selectedItems()
            if selected:
                self.ensureVisible(selected[0])

    def _scroll_to_top(self) -> None:
        self.verticalScrollBar().setValue(self.verticalScrollBar().minimum())
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().minimum())

    def _draw_arrows(self, origins: dict[str, QPointF], targets: dict[str, list[QPointF]]) -> None:
        color = self.palette().color(QPalette.ColorRole.Text)
        pen = QPen(color, 1.5)
        # Route each grantor along a single vertical line outside the cards. Reuse
        # a lane once its previous line ends, including for backward and self grants.
        spans = []
        for person, ends in targets.items():
            ys = [origins[person].y(), *(point.y() for point in ends)]
            spans.append((min(ys), max(ys), person))
        lanes: list[tuple[float, int]] = []
        for top, bottom, person in sorted(spans):
            lane = heappop(lanes)[1] if lanes and lanes[0][0] + 4 < top else len(lanes)
            heappush(lanes, (bottom, lane))
            x = -18.0 - lane * 10
            start = origins[person]
            path = QPainterPath(start)
            path.lineTo(x, start.y())
            path.moveTo(x, top)
            path.lineTo(x, bottom)
            for end in targets[person]:
                path.moveTo(x, end.y())
                path.lineTo(end)
                arrow = QPolygonF([end, end - QPointF(7, 4), end - QPointF(7, -4)])
                self.scene().addPolygon(arrow, pen, color).setZValue(-1)
            self.scene().addPath(path, pen).setZValue(-2)

    def mark_assignment(self, principal_id: str, role: ProjectRole | None) -> None:
        self.scene().clearSelection()
        card = self._cards.get((principal_id, role))
        if card is not None:
            card.setSelected(True)
            self.ensureVisible(card)
