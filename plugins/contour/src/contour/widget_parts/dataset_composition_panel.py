"""widget_parts: «Состав выборки» panel for Kraken dataset sessions.

The bridge shows this panel for every managed dataset-prepare session: creating
a new выборка (rows are the frames exported into the dataset copy, recomputed
after every write) and editing a published one (``parameters.edit_of``; rows are
the pinned composition minus removed members). Double-click navigates to the
frame; the context menu removes a frame from the composition (its files leave
the dataset copy; in an edit session the stem also stays out of the export).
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

# Rows keep their stem under a dedicated role: unmapped create-mode rows have no
# image path, and refreshes match the preserved selection by stem.
_COMPOSITION_STEM_ROLE = Qt.ItemDataRole.UserRole + 1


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
            item.setData(_COMPOSITION_STEM_ROLE, member.stem)
            item.setToolTip(self._dataset_composition_row_tooltip(member))
            list_widget.addItem(item)
        if list_widget.count() == 0:
            self._add_dataset_composition_empty_hint(list_widget)
        title = getattr(self, "dataset_composition_title_label", None)
        if title is not None:
            title.setText(self._tr("dataset_composition_title", "Состав выборки"))
            title.setVisible(True)
        list_widget.setVisible(True)

    def refresh_dataset_composition(self: Any) -> None:
        """Re-read the composition through the session provider, keeping selection."""

        provider = getattr(self, "_dataset_composition_provider", None)
        list_widget = getattr(self, "dataset_composition_list", None)
        if provider is None or list_widget is None:
            return
        current = list_widget.currentItem()
        selected_stem = str(current.data(_COMPOSITION_STEM_ROLE) or "") if current is not None else ""
        self.setup_dataset_composition(provider())
        if selected_stem:
            for index in range(list_widget.count()):
                if str(list_widget.item(index).data(_COMPOSITION_STEM_ROLE) or "") == selected_stem:
                    list_widget.setCurrentRow(index)
                    break

    def _dataset_composition_row_tooltip(self: Any, member: Any) -> str:
        if member.frame_id:
            location = self._tr("dataset_composition_row_frame", "Кадр ({x}, {y})", x=member.x, y=member.y)
        else:
            location = self._tr("dataset_composition_row_unmapped", "Кадр из папки выборки")
        if not member.has_cif:
            status = self._tr("dataset_composition_row_missing_cif", "нет CIF-разметки")
        elif getattr(self, "_dataset_composition_is_edit", False):
            status = self._tr("dataset_composition_row_exported", "Выборка: правится")
        else:
            status = self._tr("dataset_composition_row_creating", "Выборка: создаётся")
        return f"{location} · {status}"

    def _add_dataset_composition_empty_hint(self: Any, list_widget: Any) -> None:
        # In an edit session a dropped member cannot be re-added by exporting,
        # so the create hint («экспортируйте кадры») would be misleading there.
        if getattr(self, "_dataset_composition_is_edit", False):
            text = self._tr("dataset_composition_empty_hint_edit", "Состав пуст: все кадры удалены")
        else:
            text = self._tr("dataset_composition_empty_hint", "Состав пуст: экспортируйте кадры")
        hint = QListWidgetItem(text)
        hint.setFlags(Qt.ItemFlag.NoItemFlags)
        list_widget.addItem(hint)

    def _on_dataset_composition_item_activated(self: Any, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        path = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if path:
            self._activate_frame_path_from_matrix(path)

    def _on_dataset_composition_context_menu(self: Any, position: QPoint) -> None:
        list_widget = self.dataset_composition_list
        item = list_widget.itemAt(position)
        if item is None or not str(item.data(_COMPOSITION_STEM_ROLE) or ""):
            # The empty-composition hint is not a frame row.
            return
        menu = QMenu(list_widget)
        remove_action = menu.addAction(self._tr("dataset_composition_remove_action", "Удалить из выборки"))
        chosen = menu.exec(list_widget.viewport().mapToGlobal(position))
        if chosen is remove_action:
            self._remove_dataset_composition_member(item)

    def _remove_dataset_composition_member(self: Any, item: QListWidgetItem) -> None:
        stem = str(item.data(_COMPOSITION_STEM_ROLE) or "")
        if not stem:
            path = str(item.data(Qt.ItemDataRole.UserRole) or "")
            stem = Path(path).stem if path else ""
        if not stem:
            return
        handler = getattr(self, "_dataset_composition_remove_handler", None)
        if handler is not None:
            handler(stem)
        row = self.dataset_composition_list.row(item)
        if row >= 0:
            self.dataset_composition_list.takeItem(row)
        if self.dataset_composition_list.count() == 0:
            self._add_dataset_composition_empty_hint(self.dataset_composition_list)
