"""Select the machines eligible to lease batches for one server job."""

from collections.abc import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread


def _hardware_summary(hardware: dict) -> str:
    parts = [hardware.get("cpu_name")]
    if hardware.get("cpu_count"):
        parts.append(f"{hardware['cpu_count']} лог. CPU")
    if hardware.get("memory_total_bytes"):
        parts.append(f"{hardware['memory_total_bytes'] / 2**30:.1f} ГиБ RAM")
    parts.extend(gpu.get("name") for gpu in hardware.get("gpus") or ())
    return ", ".join(filter(None, parts)) or "Нет сведений"


def _resource_summary(resources: dict) -> str:
    units = {"workers": "проц.", "cpu_threads": "пот.", "memory_mb": "МиБ RAM", "vram_mb": "МиБ VRAM"}
    parts = [f"{resources[key]} {unit}" for key, unit in units.items() if resources.get(key)]
    if resources.get("device"):
        parts.append(str(resources["device"]))
    return ", ".join(parts) or "Нет сведений"


class ComputeHostsDialog(QDialog):
    def __init__(self, load_hosts: Callable[[], list[dict]], plugin_id: str, *, operation, initial=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Выбор компьютеров — {dict(contour='Contour', neuralimage='NeuralImage')[plugin_id]}")
        self.resize(900, 370)
        self.load_hosts = load_hosts
        self.plugin_id = plugin_id
        self.operation = operation
        self.training = operation == "dataset.model.train.v1"
        self._initial = set((initial or {}).get("compute_host_ids", ()))
        self.worker = None
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Компьютер", "Плагин", "Состояние", "Оборудование", "Выделено"])
        if vertical_header := self.table.verticalHeader():
            vertical_header.hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        if horizontal_header := self.table.horizontalHeader():
            horizontal_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 1024)
        self.batch_size.setValue((initial or {}).get("compute_batch_size", 8))
        if not self.training:
            form = QFormLayout()
            form.addRow("Кадров в партии", self.batch_size)
            layout.addLayout(form)
        self.status = QLabel()
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.refresh_button = QPushButton("Обновить")
        self.buttons.addButton(self.refresh_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.refresh_button.clicked.connect(self.refresh)
        layout.addWidget(self.buttons)
        self.table.itemChanged.connect(self._update_selection)
        self.refresh()

    def refresh(self):
        self.status.setText("Запрашиваем компьютеры…")
        self.refresh_button.setEnabled(False)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.worker = _BackgroundCallThread(self.load_hosts, parent=self)
        self.worker.succeeded.connect(self._populate)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _failed(self, message):
        self.table.setRowCount(0)
        self.status.setText(f"Не удалось получить список компьютеров. {message}")

    def _finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.refresh_button.setEnabled(True)

    def _populate(self, hosts):
        selected = self._initial | set(self.parameters()["compute_host_ids"])
        self._initial.clear()
        states = {"ready": "Готов", "busy": "Занят", "offline": "Нет связи"}
        self.table.blockSignals(True)
        self.table.setRowCount(len(hosts))
        for row, host in enumerate(sorted(hosts, key=lambda h: (h["hostname"].casefold(), h["plugin_id"]))):
            name = QTableWidgetItem(host["hostname"])
            name.setData(Qt.ItemDataRole.UserRole, host["host_id"])
            name.setToolTip(host["host_id"])
            eligible = (
                host["plugin_id"] == self.plugin_id
                and host["state"] in {"ready", "busy"}
                and self.operation in host["capabilities"]
            )
            name.setFlags(
                Qt.ItemFlag.ItemIsEnabled | (Qt.ItemFlag.ItemIsUserCheckable if eligible else Qt.ItemFlag.NoItemFlags)
            )
            if eligible:
                name.setCheckState(Qt.CheckState.Checked if host["host_id"] in selected else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, name)
            for column, value in enumerate(
                (
                    {"contour": "Contour", "neuralimage": "NeuralImage"}.get(host["plugin_id"], host["plugin_id"]),
                    states.get(host["state"], "Неизвестно"),
                    _hardware_summary(host["hardware"]),
                    _resource_summary(host["resources"]),
                ),
                1,
            ):
                item = QTableWidgetItem(value)
                if column == 2 and host.get("last_seen"):
                    item.setToolTip(f"Последняя связь: {host['last_seen']}")
                self.table.setItem(row, column, item)
        self.table.blockSignals(False)
        self._update_selection()

    def parameters(self) -> dict:
        names = (self.table.item(row, 0) for row in range(self.table.rowCount()))
        ids = [
            name.data(Qt.ItemDataRole.UserRole) for name in names if name and name.checkState() == Qt.CheckState.Checked
        ]
        return (
            {"compute_host_ids": ids}
            if self.training
            else {"compute_host_ids": ids, "compute_batch_size": self.batch_size.value()}
        )

    def _update_selection(self):
        count = len(self.parameters()["compute_host_ids"])
        valid = count == 1 if self.training else count > 0
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(valid)
        if count:
            self.status.setText(f"Выбрано ПК: {count}" if valid else "Для обучения выберите один компьютер.")
        elif self.table.rowCount():
            self.status.setText("Отметьте компьютеры для выполнения задания.")
        else:
            self.status.setText("На сервере ещё нет зарегистрированных компьютеров.")

    def done(self, result):
        if self.worker is None:
            super().done(result)
