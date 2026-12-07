"""manager_app: deletion reason dialog."""
from __future__ import annotations
from kraken_core.plugins import PluginInventoryItem

def _deletion_reason_dialog(parent, project_name: str) -> str | None:
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout

    dialog = QDialog(parent)
    dialog.setWindowTitle("Запросить удаление")
    layout = QVBoxLayout(dialog)
    summary = QLabel(
        f"Отправить заявку на полное удаление проекта «{project_name}»?\n"
        "После подтверждения в Kraken Admin будут удалены исходные изображения и результаты.\n"
        "До подтверждения проект останется доступен."
    )
    summary.setWordWrap(True)
    layout.addWidget(summary)
    reason = QLineEdit(dialog)
    reason.setObjectName("deletionRequestReason")
    reason.setPlaceholderText("Необязательно")
    form = QFormLayout()
    form.addRow("Причина удаления", reason)
    layout.addLayout(form)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Отправить заявку")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return reason.text()

def _plugin_panel(items: list[PluginInventoryItem], *, launch_plugin=None, server_url=None, inventory_changed=None):
    from kraken_hub.presentation.qt.plugin_updates import PluginUpdatesPanel

    return PluginUpdatesPanel(items, launch_plugin, server_url, inventory_changed)
