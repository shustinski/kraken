"""Local plugin versions and operator-selected updates in the Hub plugins page."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from PyQt6.QtCore import QEvent, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from kraken_core.plugins import PluginInventoryItem, is_plugin_launchable
from kraken_hub.infrastructure.plugin_updates import LocalPlugin, PluginRelease, check_release, install_release
from kraken_hub.presentation.qt.administration_tasks import AdministrationTasks


def _stop_plugin_processes(processes) -> None:
    """Stop plugin processes opened from the panel when its window closes."""
    for process in processes:
        if getattr(process, "poll", lambda: 0)() is None:
            process.terminate()
    for process in processes:
        wait = getattr(process, "wait", None)
        if not callable(wait):
            continue
        try:
            wait(timeout=5)
        except Exception:
            kill = getattr(process, "kill", None)
            if callable(kill):
                kill()


@dataclass
class PluginRow:
    inventory: PluginInventoryItem
    selected: QCheckBox
    versions: QLabel
    open_button: QPushButton
    action_button: QPushButton
    state: PluginRelease | None = None


class PluginUpdatesPanel(QScrollArea):
    def __init__(self, items, launch_plugin=None, server_url=None, inventory_changed=None):
        super().__init__()
        self.launch_plugin = launch_plugin
        self.server_url = server_url
        self.inventory_changed = inventory_changed
        self.plugin_processes = []
        self.rows: dict[str, PluginRow] = {}
        self.first_show = True
        self.queue: deque[str] = deque()
        self.installing = False
        host = QWidget()
        layout = QVBoxLayout(host)
        actions = QHBoxLayout()
        self.check_button = QPushButton("Проверить обновления")
        self.install_button = QPushButton("Установить или обновить выбранные")
        self.check_button.clicked.connect(self.refresh)
        self.install_button.clicked.connect(self.install_selected)
        actions.addWidget(self.check_button)
        actions.addWidget(self.install_button)
        actions.addStretch()
        layout.addLayout(actions)
        self.status = QLabel()
        layout.addWidget(self.status)
        self.tasks = AdministrationTasks(self, self.status, self.set_busy)
        for item in items:
            frame = QFrame()
            frame.setObjectName("pluginInventoryRow")
            line = QHBoxLayout(frame)
            selected = QCheckBox(item.metadata.display_name)
            selected.setAccessibleName(f"Выбрать {item.metadata.display_name}")
            selected.toggled.connect(self.update_actions)
            line.addWidget(selected, 1)
            selected.setToolTip(
                "\n".join(
                    filter(
                        None,
                        (
                            item.metadata.description,
                            ", ".join(capability.operation for capability in item.metadata.capabilities),
                        ),
                    )
                )
            )
            versions = QLabel("Версии ещё не проверены")
            versions.setWordWrap(True)
            line.addWidget(versions, 2)
            action = QPushButton("Установить")
            action.clicked.connect(partial(self.install_one, item.metadata.id))
            line.addWidget(action)
            button = QPushButton("Открыть")
            button.clicked.connect(partial(self.open_plugin, item.metadata.id))
            line.addWidget(button)
            self.rows[item.metadata.id] = PluginRow(item, selected, versions, button, action)
            layout.addWidget(frame)
        layout.addStretch()
        self.setWidgetResizable(True)
        self.setWidget(host)
        self.set_busy(False)

    def showEvent(self, event):
        super().showEvent(event)
        if self.first_show:
            self.first_show = False
            QTimer.singleShot(0, self.refresh)

    def open_plugin(self, plugin_id, checked=False):
        process = self.launch_plugin(self.rows[plugin_id].inventory.metadata)
        if process is not None:
            self.plugin_processes.append(process)
            window = self.window()
            if window is not None:
                window.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Close and not self.tasks.busy:
            _stop_plugin_processes(self.plugin_processes)
        return super().eventFilter(watched, event)

    def set_busy(self, busy):
        self.check_button.setEnabled(not busy)
        for row in self.rows.values():
            item = row.inventory
            row.open_button.setEnabled(
                bool(
                    self.launch_plugin and item.metadata.enabled and is_plugin_launchable(item) and not self.installing
                )
            )
            available = bool(row.state and row.state.selectable)
            row.selected.setEnabled(available and not self.installing)
            row.action_button.setEnabled(available and not busy)
            row.action_button.setText("Обновить" if item.installed else "Установить")
        self.update_actions()

    def update_actions(self):
        self.install_button.setEnabled(
            self.check_button.isEnabled()
            and any(row.selected.isChecked() and row.selected.isEnabled() for row in self.rows.values())
        )

    def refresh(self):
        if self.tasks.busy:
            return
        self.installing = False
        self.source = self.server_url() if self.server_url else ""
        for row in self.rows.values():
            row.state = None
            row.selected.setChecked(False)
        self.queue = deque(self.rows)
        self.next_item()

    def install_one(self, plugin_id: str, checked: bool = False) -> None:
        state = self.rows[plugin_id].state
        if self.tasks.busy or state is None or not state.selectable:
            return
        self.queue = deque([plugin_id])
        self.installing = True
        self.next_item()

    def install_selected(self):
        if self.tasks.busy:
            return
        self.queue = deque(
            key for key, row in self.rows.items() if row.selected.isChecked() and row.state and row.state.selectable
        )
        self.installing = True
        self.next_item()

    def next_item(self):
        if not self.queue:
            self.installing = False
            self.set_busy(False)
            self.status.clear()
            return
        row = self.rows[self.queue.popleft()]
        row.selected.setChecked(False)
        plugin = row.inventory.metadata
        operation: Callable[[], LocalPlugin | PluginRelease]
        if self.installing:
            assert row.state is not None
            operation = partial(install_release, row.state)
            title = f"Установка {plugin.display_name}…"
        else:
            operation = partial(check_release, plugin, self.source)
            title = f"Проверка {plugin.display_name}…"
        self.tasks.start(title, operation, partial(self.received, row), partial(self.failed, row))

    def received(self, row: PluginRow, result: LocalPlugin | PluginRelease) -> None:
        if isinstance(result, LocalPlugin):
            assert row.state is not None
            status = "Обновлено" if row.state.local.installed else "Установлено"
            state = replace(row.state, local=result, status=status)
        else:
            state = result
        row.state = state
        row.versions.setToolTip(state.source)
        local = state.local
        row.inventory = PluginInventoryItem(local.plugin, local.installed)
        if self.inventory_changed:
            self.inventory_changed(row.inventory)
        installed = (local.version or "Версия неизвестна") if local.installed else "Нет"
        if local.from_source:
            installed += " (из исходников)"
        available = state.release.version if state.release else "—"
        row.versions.setText(f"Установлено: {installed}   Доступно: {available}\n{state.status}")
        self.next_item()

    def failed(self, row, message):
        if row.state is None or not self.installing:
            row.state = None
            row.versions.setText(message)
        else:
            row.versions.setText(row.versions.text().split("\n")[0] + "\nОшибка установки: " + message)
        self.next_item()
