"""In-app notifications that open the exact task from the authorized snapshot."""

from datetime import datetime
from html import escape

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from kraken_manager.application.department_activity import department_activity

_LABELS = {
    "add_item": "Новая задача", "assign": "Назначение", "bulk_assign": "Назначение",
    "schedule": "Обновлено назначение или сроки", "redistribute": "Обновлено назначение или сроки",
    "block": "Заблокировано", "submit": "Сдано на приёмку", "return": "Возвращено на доработку",
    "reopen": "Открыто повторно", "accept": "Принято", "cancel": "Отменено", "complete": "Выполнено",
    "comment": "Комментарий", "mention": "Упоминание исполнителя", "escalate": "Повышен приоритет",
}


class DepartmentInbox(QWidget):
    taskActivated = pyqtSignal(dict)

    def __init__(self, settings, settings_key):
        super().__init__()
        self.settings = settings
        self.settings_key = settings_key
        self.entries = []
        self._read_after = self._parse(settings.value(settings_key, "") if settings_key else "")
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        self.items = QListWidget()
        self.items.setWordWrap(True)
        self.items.itemActivated.connect(lambda item: self.taskActivated.emit(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.items, 1)
        self.mark_read = QPushButton("Отметить прочитанными")
        self.mark_read.clicked.connect(self._mark_read)
        self.mark_read.setEnabled(False)
        layout.addWidget(self.mark_read)

    @staticmethod
    def _parse(value):
        try:
            at = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None
        return at if at.tzinfo is not None else None

    def set_tasks(self, tasks):
        self.entries = department_activity(tasks)
        self._render()

    def _render(self):
        self.items.clear()
        unread = 0
        for entry in self.entries:
            at = datetime.fromisoformat(entry["at"])
            new = self._read_after is None or at > self._read_after
            unread += int(new)
            text = f"{'● ' if new else ''}{_LABELS[entry['kind']]} · {entry['task']['title']}"
            local_time = at.astimezone().strftime("%d.%m.%Y %H:%M")
            author = f" · {entry['actor']}" if entry["actor"] else ""
            item = QListWidgetItem(f"{text}\n{local_time}{author}")
            if entry["text"]:
                item.setToolTip(f"<qt>{escape(entry['text'])}</qt>")
            item.setData(Qt.ItemDataRole.UserRole, entry["task"])
            self.items.addItem(item)
        self.summary.setText(f"Непрочитанных: {unread}" if self.entries else "Уведомлений пока нет.")
        self.mark_read.setEnabled(unread > 0)

    def _mark_read(self):
        if not self.entries:
            return
        self._read_after = datetime.fromisoformat(self.entries[0]["at"])
        if self.settings_key:
            self.settings.setValue(self.settings_key, self._read_after.isoformat())
        self._render()
