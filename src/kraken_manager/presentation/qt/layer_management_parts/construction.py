"""layer_management: construction."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING
from PyQt6.QtWidgets import (
    QDialogButtonBox,
    QMessageBox,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kraken_manager.presentation.qt.layer_management_parts.format_history_payload import _format_history_payload

from kraken_manager.presentation.qt.layer_management_parts.format_scalar import (
    _display_value,
    _event_type_label,
    _local_timestamp,
    _is_uuid_like,
    _property_display_value,
)
from kraken_manager.presentation.qt.text_bounds import bounded_popup_text, cap_table_row_heights


class ConstructionMixin:
    def __init__(
        self,
        snapshot: ObjectPropertiesSnapshot,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.snapshot = snapshot
        self.setObjectName("objectPropertiesDialog")
        self.setWindowTitle(f"Свойства: {snapshot.title}")
        self.setModal(True)
        self.resize(880, 620)

        tabs = QTabWidget(self)
        tabs.setObjectName("objectPropertiesTabs")
        self.properties_table = self._table(("Свойство", "Значение"))
        self.properties_table.setObjectName("objectPropertiesTable")
        properties = tuple(
            (name, value) for name, value in snapshot.properties
            if not str(name).startswith("Идентификатор")
            and not _is_uuid_like(value)
            and not any(part in str(name).casefold() for part in ("sha-256", "sha256", "fingerprint", "token"))
            and not _empty_property(value)
        )
        self.properties_table.setRowCount(len(properties))
        for row, (name, value) in enumerate(properties):
            self.properties_table.setItem(row, 0, QTableWidgetItem(str(name)))
            value_item = QTableWidgetItem(_property_display_value(str(name), value))
            value_item.setToolTip(bounded_popup_text(value_item.text()))
            self.properties_table.setItem(row, 1, value_item)
        self.properties_table.resizeRowsToContents()
        cap_table_row_heights(self.properties_table)
        parameter_actions = tuple(action for action in snapshot.actions if action[0].startswith("Сохранить параметры"))
        tabs.addTab(self._action_tab(self.properties_table, (), (), general_actions=parameter_actions), "Свойства")

        self.history_table = self._table(
            ("Дата и время", "Пользователь", "Событие", "Подробности")
        )
        self.history_table.setObjectName("objectHistoryTable")
        if snapshot.temporal_loader is not None:
            self.history_table.setToolTip(
                "Дважды щёлкните событие, чтобы открыть состояние объекта на этот момент"
            )
            self.history_table.cellDoubleClicked.connect(
                self._open_temporal_state
            )
        history_index = tabs.addTab(self.history_table, "История изменений")

        def populate_history():
            self.history_table.setRowCount(len(self.snapshot.history))
            for row, entry in enumerate(self.snapshot.history):
                timestamp = QTableWidgetItem(_local_timestamp(entry.recorded_at))
                timestamp.setToolTip(entry.recorded_at)
                self.history_table.setItem(row, 0, timestamp)
                self.history_table.setItem(row, 1, QTableWidgetItem(entry.actor or "—"))
                event_item = QTableWidgetItem(_event_type_label(entry.event_type))
                event_item.setToolTip(entry.event_type)
                self.history_table.setItem(row, 2, event_item)
                summary = _format_history_payload(entry.event_type, entry.payload)
                details = QTableWidgetItem(summary)
                details.setToolTip(bounded_popup_text(_display_value(entry.payload)))
                self.history_table.setItem(row, 3, details)
            self.history_table.resizeRowsToContents()
            cap_table_row_heights(self.history_table)
            tabs.setTabText(history_index, f"История изменений ({len(self.snapshot.history)})")

        def load_history(index):
            loader = self.snapshot.history_loader
            if index == history_index and loader is not None:
                try:
                    entries = loader()
                except Exception as exc:
                    QMessageBox.warning(self, "Не удалось загрузить историю", str(exc))
                    return
                self.snapshot = replace(self.snapshot, history=entries, history_loader=None)
                populate_history()

        if snapshot.history_loader is None:
            populate_history()
        else:
            tabs.currentChanged.connect(load_history)

        def mapping_tab(name, title, columns, row_actions=(), general_actions=()):
            rows = list(getattr(snapshot, name))
            loader = getattr(snapshot, name + "_loader")
            table = self._mapping_table(rows, columns)
            table.setObjectName(f"object{name.title()}Table")
            index = tabs.addTab(
                self._action_tab(table, rows, row_actions, general_actions=general_actions),
                title if loader else f"{title} ({len(rows)})",
            )
            if loader is not None:

                def load(selected):
                    if selected != index:
                        return
                    try:
                        values = loader()
                    except Exception as exc:
                        QMessageBox.warning(self, f"Не удалось загрузить: {title}", str(exc))
                        return
                    rows[:] = values
                    self._populate_mapping_table(table, rows, columns)
                    self.snapshot = replace(self.snapshot, **{name: values, name + "_loader": None})
                    tabs.setTabText(index, f"{title} ({len(values)})")
                    tabs.currentChanged.disconnect(load)

                tabs.currentChanged.connect(load)
            return table

        self.notes_table = mapping_tab(
            "notes",
            "Заметки",
            (
                ("revision", "Ревизия"),
                ("body", "Текст"),
                ("author", "Автор"),
                ("recorded_at", "Дата и время"),
            ),
            general_actions=tuple(action for action in snapshot.actions if action not in parameter_actions),
        )
        self.files_table = mapping_tab(
            "files",
            "Файлы",
            (
                ("name", "Название"),
                ("scope", "Тип"),
                ("active_version", "Активная версия"),
                ("archived", "Архив"),
            ),
            row_actions=snapshot.file_actions,
        )
        self.versions_table = mapping_tab(
            "versions",
            "Версии",
            (
                ("filename", "Имя"),
                ("size", "Размер"),
                ("author", "Автор"),
                ("created_at", "Дата"),
                ("parent", "Родитель"),
                ("tool", "Инструмент"),
                ("provenance", "Provenance"),
                ("active", "Активная"),
            ),
            row_actions=snapshot.version_actions,
        )

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Закрыть")
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(tabs, 1)
        layout.addWidget(buttons)

if TYPE_CHECKING:
    from kraken_manager.presentation.qt.layer_management_parts.format_scalar import ObjectPropertiesSnapshot


def _empty_property(value: object) -> bool:
    return value is None or (
        isinstance(value, (str, Mapping, tuple, list, set)) and not value
    )
