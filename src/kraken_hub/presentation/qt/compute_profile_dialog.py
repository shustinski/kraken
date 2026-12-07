"""Local settings for one background compute plugin."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from kraken_agent.compute_daemon import DaemonProfile, set_autostart, start_daemon


class ComputeProfileDialog(QDialog):
    def __init__(self, plugin_id: str, data_dir: Path, server_url: str, parent=None):
        super().__init__(parent)
        self.plugin_id = plugin_id
        self.data_dir = data_dir
        self.path = data_dir / "compute" / plugin_id / "profile.json"
        self.setWindowTitle(
            "Вычисления на этом ПК — " + {"contour": "Contour", "neuralimage": "NeuralImage"}[plugin_id]
        )
        self.resize(590, 360)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.url = QLineEdit(server_url)
        form.addRow("Адрес Kraken Server", self.url)
        self.token = self._file_field(form, "Файл машинного токена")
        self.registry = self._file_field(form, "Файл команд плагина")
        self.registry.setPlaceholderText("Необязательно при запуске из Python")
        self.threads = self._number(form, "Всего потоков CPU", 1, 4096, 1)
        self.workers = self._number(form, "Процессов Contour", 1, 4096, 1) if plugin_id == "contour" else None
        if self.workers is not None:
            self.workers.setMaximum(self.threads.value())
            self.threads.valueChanged.connect(self._update_worker_limit)
        self.memory = self._number(form, "Оперативная память, МиБ", 1, 2**31 - 1, 4096)
        self.device = QComboBox()
        self.device.setEditable(True)
        self.device.addItems(["cpu", "cuda:0"])
        self.vram = None
        if plugin_id == "neuralimage":
            form.addRow("Устройство", self.device)
            self.vram = self._number(form, "Видеопамять, МиБ", 0, 2**31 - 1, 0)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for title, action in (
            ("Сохранить", "save"),
            ("Запустить", "start"),
            ("Включить автозапуск", "enable"),
            ("Выключить автозапуск", "disable"),
        ):
            button = QPushButton(title)
            button.clicked.connect(lambda _, op=action: self.apply(op))
            if action in {"enable", "disable"}:
                button.setEnabled(os.name == "nt")
            actions.addWidget(button)
        if self.path.is_file():
            try:
                profile = DaemonProfile.load(self.path, plugin_id)
            except (OSError, ValueError, KeyError) as exc:
                self.status.setText(f"Не удалось загрузить профиль. Проверьте параметры перед сохранением. {exc}")
                return
            self.url.setText(profile.server_url)
            self.token.setText(str(profile.token_file or ""))
            self.registry.setText(str(profile.plugins_config or ""))
            self.threads.setValue(profile.resources.cpu_threads)
            self.memory.setValue(profile.resources.memory_mb)
            if self.workers is not None:
                self.workers.setValue(profile.resources.workers)
            if self.vram is not None:
                self.device.setCurrentText(profile.resources.device)
                self.vram.setValue(profile.resources.vram_mb)

    def _file_field(self, form, label):
        row = QHBoxLayout()
        field = QLineEdit()
        row.addWidget(field)
        browse = QPushButton("Обзор…")
        row.addWidget(browse)

        def choose():
            name, _ = QFileDialog.getOpenFileName(self, label, field.text())
            if name:
                field.setText(name)

        browse.clicked.connect(choose)
        form.addRow(label, row)
        return field

    @staticmethod
    def _number(form, label, minimum, maximum, initial):
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(initial)
        form.addRow(label, widget)
        return widget

    def _update_worker_limit(self, cpus):
        if self.workers is not None:
            self.workers.setMaximum(min(cpus, 61) if os.name == "nt" else cpus)

    def save_profile(self):
        value = {
            "server_url": self.url.text().strip(),
            "resources": {
                "cpu_threads": self.threads.value(),
                "workers": self.workers.value() if self.workers else 1,
                "memory_mb": self.memory.value(),
                "device": self.device.currentText().strip(),
                "vram_mb": self.vram.value() if self.vram else 0,
            },
        }
        for key, field in (("token_file", self.token), ("plugins_config", self.registry)):
            if field.text().strip():
                value[key] = field.text().strip()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as temporary:
            candidate = Path(temporary.name)
        try:
            candidate.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
            profile = DaemonProfile.load(candidate, self.plugin_id)
            profile.token()
            os.replace(candidate, self.path)
        finally:
            candidate.unlink(missing_ok=True)

    def apply(self, action):
        try:
            if action != "disable":
                self.save_profile()
            if action in {"enable", "disable"}:
                set_autostart(self.plugin_id, self.path, self.data_dir, enabled=action == "enable")
            elif action == "start":
                start_daemon(self.plugin_id, self.path, self.data_dir)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            self.status.setText(str(exc))
            return
        self.status.setText(
            {
                "enable": "Автозапуск при входе в Windows включён.",
                "disable": "Автозапуск отключён.",
                "save": "Профиль сохранён.",
                "start": "Запуск запрошен. Готовность появится в списке компьютеров.",
            }[action]
        )
