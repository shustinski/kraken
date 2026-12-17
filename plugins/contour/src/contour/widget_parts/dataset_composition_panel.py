"""widget_parts: «Состав выборки» panel for dataset-edit sessions.

The bridge shows this panel only for managed sessions that edit a published
dataset (``parameters.edit_of``). Rows are the current composition frames:
double-click navigates to the frame; the context menu removes a frame from the
composition (its files leave the dataset copy and the export scope).
"""

from __future__ import annotations

from typing import Any

from contour.widget_parts._imports import (
    Path,
    QListWidgetItem,
    QMenu,
    QPoint,
    Qt,
)


class DatasetCompositionPanelMixin:
    def setup_dataset_composition(self: Any, members: object) -> None:
        """Fill the panel with composition rows and reveal it for this session."""

        list_widget = getattr(self, "dataset_composition_list", None)
        if list_widget is None:
            return
        list_widget.clear()
        for member in members:
            item = QListWidgetItem(member.stem)
            item.setData(Qt.ItemDataRole.UserRole, member.image_path)
            item.setToolTip(
                self._tr(
                    "dataset_composition_row_tooltip",
                    "Кадр ({x}, {y}) · Выборка: правится",
                    x=member.x,
                    y=member.y,
                )
            )
            list_widget.addItem(item)
        title = getattr(self, "dataset_composition_title_label", None)
        if title is not None:
            title.setText(self._tr("dataset_composition_title", "Состав выборки"))
            title.setVisible(True)
        list_widget.setVisible(True)

    def _on_dataset_composition_item_activated(self: Any, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        path = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if path:
            self._activate_frame_path_from_matrix(path)

    def _on_dataset_composition_context_menu(self: Any, position: QPoint) -> None:
        list_widget = self.dataset_composition_list
        item = list_widget.itemAt(position)
        if item is None:
            return
        menu = QMenu(list_widget)
        remove_action = menu.addAction(self._tr("dataset_composition_remove_action", "Удалить из выборки"))
        chosen = menu.exec(list_widget.viewport().mapToGlobal(position))
        if chosen is remove_action:
            self._remove_dataset_composition_member(item)

    def _remove_dataset_composition_member(self: Any, item: QListWidgetItem) -> None:
        path = str(item.data(Qt.ItemDataRole.UserRole) or "")
        handler = getattr(self, "_dataset_composition_remove_handler", None)
        if handler is not None and path:
            handler(Path(path).stem)
        row = self.dataset_composition_list.row(item)
        if row >= 0:
            self.dataset_composition_list.takeItem(row)
