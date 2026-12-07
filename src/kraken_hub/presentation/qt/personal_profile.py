"""The signed-in user's accounts, project access, work and recent events."""

from __future__ import annotations

from contextvars import copy_context
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .parts.layer_create_thread import _BackgroundCallThread
from kraken_manager.domain.roles import current_acting_role
from kraken_manager.presentation.qt.layer_management_parts.format_scalar import _local_timestamp


class _ProfileRows(QAbstractTableModel):
    def __init__(self, columns, parent):
        super().__init__(parent)
        self.columns = columns
        self.rows = []

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            key = self.columns[index.column()][0]
            value = self.rows[index.row()].get(key, "")
            if key == "time" and value:
                return _local_timestamp(value)
            return ", ".join(value) if isinstance(value, (list, tuple)) else value
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.columns[section][1]
        return None


def _label(text=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return widget


class _ProfileList(QWidget):
    openRequested = pyqtSignal(dict)

    def __init__(self, key, columns, *, empty_text, button_text):
        super().__init__()
        self.key = key
        self.empty_text = empty_text
        layout = QVBoxLayout(self)
        self.table = QTableView()
        self.table.setObjectName("profile_" + key)
        self.model = _ProfileRows(columns, self)
        self.table.setModel(self.model)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.activated.connect(self._open)
        self.table.selectionModel().currentChanged.connect(self._selected)
        layout.addWidget(self.table, 1)
        self.details = _label()
        layout.addWidget(self.details)
        self.open_button = QPushButton(button_text)
        self.open_button.clicked.connect(lambda: self._open(self.table.currentIndex()))
        layout.addWidget(self.open_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.clear()

    def clear(self):
        self.model.replace([])
        self.table.hide()
        self.details.hide()
        self.open_button.hide()

    def display(self, rows):
        self.model.replace(rows)
        self.table.setVisible(bool(rows))
        self.open_button.setVisible(bool(rows))
        if rows:
            self.table.selectRow(0)
        else:
            self.details.setText(self.empty_text)
            self.details.show()

    def _selected(self, index, _previous):
        if not index.isValid():
            self.open_button.setEnabled(False)
            return
        row = self.model.rows[index.row()]
        self.open_button.setEnabled(bool(row.get("target_kind")))
        if self.key == "projects":
            rights = ", ".join(row["permissions"])
            acting = row.get("acting_role")
            lines = [f"Рабочая роль: {acting}"] if acting else []
            lines.append("Доступные действия: " + (rights or "нет"))
            if row.get("conditional_permissions"):
                lines.append("После проверки учётной записи GitLab: " + ", ".join(row["conditional_permissions"]))
            self.details.setText("\n".join(lines))
            self.details.show()
        else:
            self.details.hide()

    def _open(self, index):
        if index.isValid() and self.open_button.isEnabled():
            self.openRequested.emit(self.model.rows[index.row()])


class PersonalProfilePage(QWidget):
    openRequested = pyqtSignal(dict)
    identityReady = pyqtSignal(object, object)

    def __init__(self, service, session, background_workers):
        super().__init__()
        self.service = service
        self.session = session
        self._workers = background_workers
        self._worker = None
        self._loaded_context = None
        self.identityReady.connect(self._display_identity)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        title_row = QHBoxLayout()
        title = QLabel("Мой профиль")
        title.setObjectName("pageTitle")
        title_row.addWidget(title, 1)
        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.clicked.connect(self.refresh)
        title_row.addWidget(self.refresh_button)
        layout.addLayout(title_row)
        self.accounts = QHBoxLayout()
        layout.addLayout(self.accounts)
        self.status = _label()
        layout.addWidget(self.status)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        work = (("title", "Работа"), ("project_name", "Проект"), ("state", "Состояние"))
        specs = (
            (
                "projects",
                "Доступные проекты",
                (("name", "Проект"), ("location", "Расположение"), ("roles", "Мои роли")),
                "Доступных проектов нет.",
                "Открыть проект",
            ),
            ("assigned", "Мне назначено", work, "Назначенных работ нет.", "Открыть работу"),
            ("issued", "Я поручил", work, "Порученных работ нет.", "Открыть работу"),
            (
                "recent",
                "Последние действия",
                (("title", "Действие"), ("project_name", "Проект"), ("time", "Когда")),
                "Действий пока нет.",
                "Перейти",
            ),
        )
        self.sections = {}
        self.tab_titles = {}
        for key, label, columns, empty, button in specs:
            section = _ProfileList(key, columns, empty_text=empty, button_text=button)
            section.openRequested.connect(self._open_target)
            self.tabs.addTab(section, label)
            self.sections[key] = section
            self.tab_titles[key] = label

    def _context(self):
        backend = getattr(self.service, "remote", self.service)
        return (
            backend,
            id(getattr(backend, "auth", None)),
            getattr(backend, "acting_role", None),
            current_acting_role(),
            self.session.principal.id,
        )

    def _open_target(self, row):
        if self._context() == self._loaded_context:
            self.openRequested.emit(row)
        else:
            self.refresh()

    def refresh(self):
        if self._worker is not None:
            return
        context = self._context()
        self._loaded_context = None
        self._show_accounts([])
        for key, section in self.sections.items():
            section.clear()
            self.tabs.setTabText(self.tabs.indexOf(section), self.tab_titles[key])
        self.status.setText("Загрузка профиля…")
        self.status.show()
        self.refresh_button.setEnabled(False)
        caller = copy_context()
        worker = _BackgroundCallThread(lambda: caller.run(self._load, context), parent=self)
        self._worker = worker
        self._workers.add(worker)
        worker.succeeded.connect(lambda data: self._display_activity(context, data))
        worker.failed.connect(self.status.setText)

        def finished():
            self._workers.discard(worker)
            self._worker = None
            self.refresh_button.setEnabled(True)
            worker.deleteLater()
            if context != self._context() and self.isVisible():
                self.refresh()

        worker.finished.connect(finished)
        worker.start()

    def _load(self, context):
        from kraken_hub.application.profile_identity import load_identity
        from kraken_hub.application.profile_activity import load_activity

        identity = load_identity(self.service, self.session)
        self.identityReady.emit(context, identity)
        activity = load_activity(
            self.service,
            self.session,
            identity["projects"],
            remote_principal_id=identity.get("remote_principal_id", ""),
        )
        return activity, identity.get("warnings", ())

    def _display_identity(self, context, identity):
        if context != self._context():
            return
        self._loaded_context = context
        self._show_accounts(identity["accounts"])
        self.sections["projects"].display(
            [{**project, "project_id": project["id"], "target_kind": "project"} for project in identity["projects"]]
        )
        self.status.setText("Загрузка работ и последних действий…")

    def _display_activity(self, context, result):
        if context != self._context():
            return
        activity, identity_warnings = result
        for key in ("assigned", "issued", "recent"):
            section = self.sections[key]
            section.display(activity[key])
            if key in {"assigned", "issued"}:
                self.tabs.setTabText(self.tabs.indexOf(section), f"{self.tab_titles[key]} ({len(activity[key])})")
        notices = [*identity_warnings, *activity.get("warnings", ())]
        self.status.setText("\n".join(notices))
        self.status.setVisible(bool(notices))

    def _show_accounts(self, accounts):
        while self.accounts.count():
            self.accounts.takeAt(0).widget().deleteLater()
        for account in accounts:
            card = QGroupBox(account["location"])
            form = QFormLayout(card)
            for key, label in (
                ("name", "Имя"),
                ("login", "Логин"),
                ("provider", "Способ входа"),
                ("email", "Электронная почта"),
                ("status", "Статус"),
                ("department", "Отдел"),
                ("groups", "Группы"),
                ("global_roles", "Общие роли"),
            ):
                value = account.get(key)
                if key == "groups" and len(value or ()) > 5:
                    group_list = QPlainTextEdit("\n".join(value))
                    group_list.setReadOnly(True)
                    group_list.setMaximumHeight(group_list.fontMetrics().lineSpacing() * 3 + 12)
                    form.addRow(f"Группы ({len(value)})", group_list)
                elif value:
                    form.addRow(label, _label(", ".join(value) if isinstance(value, (tuple, list)) else str(value)))
            self.accounts.addWidget(card, 1)
