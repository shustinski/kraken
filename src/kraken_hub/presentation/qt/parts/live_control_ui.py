"""Visible opt-in switch for local assistant control of the working Hub."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMainWindow, QMessageBox

from kraken_inspector.live_host import LiveControlHost


def with_live_plugin_context(launcher: Callable, host: LiveControlHost) -> Callable:
    def launch(plugin, *, arguments: tuple[str, ...] = ()):
        environment = host.environment()
        if environment:
            return launcher(plugin, arguments=arguments, live_environment=environment)
        return launcher(plugin, arguments=arguments)

    return launch


def install_live_control_action(shell: QMainWindow, host: LiveControlHost) -> QAction:
    action = QAction("Локальный помощник: выключен", shell)
    action.setObjectName("krakenLocalAssistantControl")
    action.setCheckable(True)
    action.setToolTip("Когда включено, локальные MCP-клиенты могут действовать в этой сессии от вашего имени")

    def change_control(enabled: bool) -> None:
        try:
            if enabled:
                host.enable()
            else:
                host.disable()
        except (OSError, RuntimeError, ValueError, ConnectionError) as exc:
            action.setChecked(False)
            QMessageBox.warning(shell, "Локальный помощник", f"Не удалось включить управление:\n{exc}")
            return
        action.setText("Локальный помощник: включён" if enabled else "Локальный помощник: выключен")
        shell.statusBar().showMessage(
            "Локальный помощник может управлять этой сессией" if enabled else "Доступ локального помощника отключён",
            8000,
        )

    action.triggered.connect(change_control)
    shell.view_menu.addAction(action)
    return action
