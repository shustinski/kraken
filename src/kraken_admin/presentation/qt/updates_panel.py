"""Publish local installers to the server's configured update directory."""

import re
from functools import partial
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from kraken_admin.infrastructure.update_publication import publish_update
from kraken_core.update_products import UPDATE_PRODUCTS
from kraken_core.update_ui import UpdateWorker


class UpdatesPanel(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.root: Path | None = None
        self.worker: UpdateWorker | None = None
        self.installer: Path | None = None
        layout = QVBoxLayout(self)
        self.destination = QLabel()
        self.destination.setWordWrap(True)
        layout.addWidget(self.destination)
        self.form = QWidget()
        fields = QFormLayout(self.form)
        self.product = QComboBox()
        for key, title in UPDATE_PRODUCTS.items():
            self.product.addItem(title, key)
        fields.addRow("Программа", self.product)
        self.channel = QComboBox()
        self.channel.addItem("Стабильный", "stable")
        self.channel.addItem("Бета", "beta")
        fields.addRow("Канал", self.channel)
        file_row = QHBoxLayout()
        self.filename = QLineEdit()
        self.filename.setReadOnly(True)
        file_row.addWidget(self.filename)
        self.browse = QPushButton("Выбрать файл…")
        self.browse.clicked.connect(self.choose_file)
        file_row.addWidget(self.browse)
        fields.addRow("Установщик Windows", file_row)
        self.version = QLineEdit()
        self.version.setPlaceholderText("Например, 1.2.3")
        fields.addRow("Номер версии", self.version)
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("Что добавлено или исправлено для сотрудников?")
        fields.addRow("Список изменений", self.notes)
        self.publish = QPushButton("Опубликовать обновление")
        self.publish.clicked.connect(self.start)
        fields.addRow("", self.publish)
        layout.addWidget(self.form)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch()
        QApplication.instance().aboutToQuit.connect(self.wait_for_publication)
        self.set_root(None)

    def set_root(self, root: Path | None) -> None:
        self.root = root
        self.destination.setText(
            f"Папка публикации: {root}" if root else "Откройте server.toml с настроенным каталогом [updates].root."
        )
        self.form.setEnabled(root is not None)
        self.status.clear()

    def choose_file(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Выберите установщик", "", "Установщики Windows (*.exe)")
        if filename:
            self.installer = Path(filename)
            self.filename.setText(filename)
            stem = self.installer.stem.lower()
            for key in UPDATE_PRODUCTS:
                prefix = "krakendesktop" if key == "kraken-hub" else key
                if re.match(re.escape(prefix) + r"(?:setup|[-_. ]|$)", stem):
                    self.product.setCurrentIndex(self.product.findData(key))
                    break
            match = re.search(r"(?<![0-9.])([0-9]+(?:\.[0-9]+){1,3})$", self.installer.stem)
            self.version.setText(match[1] if match else "")

    def start(self) -> None:
        if self.worker is not None or self.root is None:
            return
        if self.installer is None:
            self.status.setText("Выберите установщик Windows.")
            return
        product = self.product.currentData()
        channel = self.channel.currentData()
        version = self.version.text().strip()
        operation = partial(
            publish_update, self.root, product, channel, version, self.installer, self.notes.toPlainText()
        )
        self.form.setEnabled(False)
        self.status.setText(f"Публикуется {self.installer.name}: копирование и проверка SHA-256…")
        self.worker = UpdateWorker(operation, self)
        self.worker.failed.connect(self.status.setText)
        self.worker.succeeded.connect(self.published)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def wait_for_publication(self) -> None:
        if self.worker is not None:
            self.worker.wait()

    def published(self, manifest: Path) -> None:
        relative = manifest.relative_to(self.root.resolve()).as_posix()
        self.status.setText(
            f"Опубликовано: {self.product.currentText()} {self.version.text().strip()} "
            f"({self.channel.currentText()}).\nАдрес манифеста на сервере: /api/v1/updates/{relative}"
        )

    def finished(self) -> None:
        self.worker.deleteLater()
        self.worker = None
        self.form.setEnabled(self.root is not None)
