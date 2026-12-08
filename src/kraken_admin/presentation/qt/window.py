"""Local Qt console for Kraken Server administration."""

from __future__ import annotations

import sys
from pathlib import Path

from kraken_server.configuration import default_local_config_path
from kraken_admin.application.accounts import (
    account_rows,
    account_type_label,
    audit_rows,
    create_account,
    delete_account,
    display_name_for,
    maintainer_rows,
    project_rows,
    reset_password,
    revoke_maintainer,
    revoke_sessions,
    set_account_enabled,
)
from kraken_admin.infrastructure.composition import connect_local_admin

_AUDIT_LABELS = {
    "account.created": "Создан пользователь",
    "account.deleted": "Учётная запись удалена",
    "account.enabled": "Пользователь включён",
    "account.disabled": "Пользователь отключён",
    "account.password_reset": "Сброшен пароль",
    "sessions.revoked": "Завершены сеансы",
    "global_role.granted": "Назначена серверная роль",
    "global_role.revoked": "Отозвана серверная роль",
    "project.roles_changed": "Изменены проектные роли",
    "project.deletion_started": "Подтверждено удаление проекта",
    "project.deletion_rejected": "Заявка на удаление отклонена",
    "project.deleted": "Проект полностью удалён",
    "deletion.auto_confirm_enabled": "Включено автоподтверждение удалений",
    "deletion.auto_confirm_disabled": "Выключено автоподтверждение удалений",
}


def main(argv: list[str] | None = None) -> int:
    del argv
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        print("Для окна администратора установите PyQt6: uv sync --extra desktop", file=sys.stderr)
        return 2
    from kraken_core.qt import configure_application_identity
    from kraken_core.version import application_version
    from kraken_core.styles import load_shared_stylesheet
    from PyQt6.QtCore import QTimer

    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName("Kraken Admin")
    configure_application_identity(application, app_id="kraken-admin")
    application.setApplicationVersion(application_version())
    application.setStyleSheet(load_shared_stylesheet())
    window = AdminWindow()
    window.show()
    QTimer.singleShot(0, lambda: window.open_config(window.remembered_config_path()))
    return int(application.exec())


class AdminWindow:
    """Built lazily so tests can construct the widgets after QApplication exists."""

    def __init__(self) -> None:
        from PyQt6.QtWidgets import (
            QHBoxLayout,
            QLabel,
            QPushButton,
            QTabWidget,
            QVBoxLayout,
            QWidget,
        )

        self._accounts = None
        self._services = None
        self._config_path: Path | None = None
        self._filling = False
        self._deletion_busy = False

        self.window = QWidget()
        self.window.setObjectName("krakenAdminWindow")
        self.window.setWindowTitle("Kraken Admin")
        self.window.resize(960, 640)
        layout = QVBoxLayout(self.window)

        header = QHBoxLayout()
        self.status = QLabel("Конфигурация не открыта")
        self.status.setObjectName("adminConfigStatus")
        open_button = QPushButton("Открыть server.toml…")
        open_button.clicked.connect(self._choose_config)
        refresh_button = QPushButton("Обновить")
        refresh_button.clicked.connect(self.reload)
        header.addWidget(self.status, 1)
        header.addWidget(open_button)
        header.addWidget(refresh_button)
        layout.addLayout(header)

        tabs = QTabWidget(self.window)
        from .server_panel import ServerPanel
        from .roles_panel import RolesPanel
        from .deletion_panel import DeletionPanel
        from .updates_panel import UpdatesPanel

        self.server_panel = ServerPanel(self)
        self.roles_panel = RolesPanel(self)
        self.deletion_panel = DeletionPanel(self)
        self.updates_panel = UpdatesPanel(self.window)
        tabs.addTab(self.server_panel, "Сервер")
        tabs.addTab(self._build_accounts_tab(), "Учётные записи")
        tabs.addTab(self._build_projects_tab(), "Проекты")
        tabs.addTab(self.roles_panel, "Матрица ролей")
        tabs.addTab(self.deletion_panel, "Заявки на удаление")
        tabs.addTab(self._build_audit_tab(), "Журнал")
        tabs.addTab(self.updates_panel, "Обновления")
        layout.addWidget(tabs, 1)

    def show(self) -> None:
        self.window.show()

    def open_config(self, path: Path) -> None:
        if self.updates_panel.worker is not None:
            self._report("Публикация обновления", "Дождитесь завершения публикации перед сменой конфигурации.")
            return
        if self.server_panel.runtime.running or self._deletion_busy:
            self._report("Конфигурация используется", "Остановите сервер и дождитесь завершения удаления.")
            return
        self.updates_panel.set_root(None)
        if not path.is_file():
            self.status.setText(f"Нет файла {path}")
            return
        try:
            from kraken_server.configuration import ServerConfig

            config = ServerConfig.load(path)
            self.updates_panel.set_root(config.updates_root)
            self._config_path = path.resolve()
            self._remember_config(self._config_path)
            self.status.setText(str(self._config_path))
            if self._services is not None and hasattr(self._services, "engine"):
                self._services.engine.dispose()
            self._accounts = None
            self._services = None
            accounts, services = connect_local_admin(path)
        except Exception as exc:  # noqa: BLE001 - UI reports the connection failure
            self._report("Не удалось подключиться к базе", exc)
            return
        self._accounts = accounts
        previous = self._services
        self._services = services
        if previous is not None and hasattr(previous, "engine"):
            previous.engine.dispose()
        self._config_path = path
        self.status.setText(str(path))
        self.reload()

    def reload(self) -> None:
        try:
            self._fill_accounts()
            self._fill_projects()
            self._fill_audit()
            self.roles_panel.reload()
            self.deletion_panel.reload()
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._report("Не удалось обновить данные", exc)

    def _build_accounts_tab(self):
        from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QTableWidget, QVBoxLayout, QWidget

        page = QWidget()
        layout = QVBoxLayout(page)
        self.accounts = QTableWidget(0, 5, page)
        self.accounts.setObjectName("adminAccountsTable")
        self.accounts.setHorizontalHeaderLabels(("Пользователь", "Логин", "Тип", "Состояние", "Создан"))
        self.accounts.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.accounts.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.accounts.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.accounts, 1)
        actions = QHBoxLayout()
        buttons = (
            ("Создать…", self._create_account),
            ("Включить", lambda: self._set_enabled(True)),
            ("Отключить", lambda: self._set_enabled(False)),
            ("Удалить…", self._delete_account),
            ("Новый пароль…", self._reset_password),
            ("Завершить сеансы", self._revoke_sessions),
        )
        for title, slot in buttons:
            button = QPushButton(title)
            button.clicked.connect(slot)
            actions.addWidget(button)
        actions.addStretch(1)
        layout.addLayout(actions)
        return page

    def _build_projects_tab(self):
        from PyQt6.QtWidgets import QListWidget, QPushButton, QSplitter, QTableWidget, QVBoxLayout, QWidget

        page = QWidget()
        splitter = QSplitter(page)
        outer = QVBoxLayout(page)
        outer.addWidget(splitter, 1)
        self.projects = QListWidget()
        self.projects.setObjectName("adminProjectsList")
        self.projects.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.maintainers = QTableWidget(0, 3)
        self.maintainers.setObjectName("adminMaintainersTable")
        self.maintainers.setHorizontalHeaderLabels(("Логин", "Пользователь", "Роль"))
        self.maintainers.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.maintainers.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.maintainers.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.maintainers.horizontalHeader().setStretchLastSection(True)
        self.projects.currentRowChanged.connect(self._project_selection_changed)
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.addWidget(self.maintainers, 1)
        revoke = QPushButton("Изменить роли…")
        revoke.clicked.connect(self._edit_project_roles)
        remove_project = QPushButton("Удалить проект…")
        remove_project.setObjectName("adminDeleteProject")
        remove_project.clicked.connect(self._delete_project)
        side_layout.addWidget(revoke)
        side_layout.addWidget(remove_project)
        splitter.addWidget(self.projects)
        splitter.addWidget(side)
        splitter.setStretchFactor(1, 1)
        return page

    def _build_audit_tab(self):
        from PyQt6.QtWidgets import QTableWidget, QVBoxLayout, QWidget

        page = QWidget()
        layout = QVBoxLayout(page)
        self.audit = QTableWidget(0, 3, page)
        self.audit.setObjectName("adminAuditTable")
        self.audit.setHorizontalHeaderLabels(("Время", "Действие", "Пользователь"))
        self.audit.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.audit, 1)
        return page

    def _choose_config(self) -> None:
        from PyQt6.QtWidgets import QFileDialog

        start = self._config_path or self.remembered_config_path()
        selected, _filter = QFileDialog.getOpenFileName(
            self.window,
            "server.toml",
            str(start if start.is_file() else start.parent),
            "TOML (*.toml)",
        )
        if selected:
            self.open_config(Path(selected))

    def remembered_config_path(self) -> Path:
        stored = str(_config_settings().value("config/last-path", "") or "")
        candidate = Path(stored) if stored else default_local_config_path()
        if candidate.is_file():
            return candidate
        return default_local_config_path()

    def _remember_config(self, path: Path) -> None:
        settings = _config_settings()
        settings.setValue("config/last-path", str(path))
        settings.sync()

    def _fill_accounts(self) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QTableWidgetItem

        self._filling = True
        try:
            rows = [] if self._accounts is None else account_rows(self._accounts)
            self.accounts.setRowCount(len(rows))
            for row, value in enumerate(rows):
                name = QTableWidgetItem(str(value["display_name"]))
                name.setData(Qt.ItemDataRole.UserRole, str(value["username"]))
                self.accounts.setItem(row, 0, name)
                self.accounts.setItem(row, 1, QTableWidgetItem(str(value["username"])))
                self.accounts.setItem(row, 2, QTableWidgetItem(account_type_label(value["auth_provider"])))
                self.accounts.setItem(row, 3, QTableWidgetItem("активна" if value["enabled"] else "отключена"))
                self.accounts.setItem(row, 4, QTableWidgetItem(str(value["created_at"])))
        finally:
            self._filling = False

    def _fill_projects(self) -> None:
        from PyQt6.QtCore import QSignalBlocker, Qt
        from PyQt6.QtWidgets import QListWidgetItem

        current = self._selected_project_id()
        with QSignalBlocker(self.projects):
            self.projects.clear()
            self.maintainers.setRowCount(0)
            for project in project_rows(self._services) if self._services is not None else ():
                label = project["name"]
                if project["state"] and project["state"] != "active":
                    label = f"{label} ({project['state']})"
                item = QListWidgetItem(str(label))
                item.setData(Qt.ItemDataRole.UserRole, project["project_id"])
                self.projects.addItem(item)
                if project["project_id"] == current:
                    self.projects.setCurrentItem(item)
            if self.projects.currentRow() < 0 and self.projects.count():
                self.projects.setCurrentRow(0)
        self._fill_maintainers()

    def _project_selection_changed(self, _row: int) -> None:
        try:
            self._fill_maintainers()
        except Exception as exc:  # Qt slot boundary: report failure for the newly selected project.
            self.maintainers.setRowCount(0)
            self._report("Не удалось загрузить сопровождающих проекта", exc)

    def _fill_maintainers(self) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QTableWidgetItem

        project_id = self._selected_project_id()
        rows = []
        if self._services is not None and project_id:
            rows = maintainer_rows(self._services, project_id)
        self.maintainers.setRowCount(len(rows))
        for row, value in enumerate(rows):
            login = QTableWidgetItem(value["username"])
            login.setData(Qt.ItemDataRole.UserRole, value["username"])
            self.maintainers.setItem(row, 0, login)
            self.maintainers.setItem(row, 1, QTableWidgetItem(value["display_name"]))
            self.maintainers.setItem(row, 2, QTableWidgetItem(value.get("role", "maintainer")))

    def _edit_project_roles(self) -> None:
        project_id = self._selected_project_id()
        for column, project in enumerate(self.roles_panel.projects, 1):
            if str(project["project_id"]) == project_id:
                self.roles_panel.table.setCurrentCell(0, column)
                self.roles_panel.graph()
                return

    def _fill_audit(self) -> None:
        from PyQt6.QtWidgets import QTableWidgetItem

        rows = [] if self._accounts is None else audit_rows(self._accounts)
        self.audit.setRowCount(len(rows))
        for row, event in enumerate(rows):
            action = str(event.get("action", ""))
            details = event.get("details", {})
            if not isinstance(details, dict):
                details = {}
            target = display_name_for(
                event.get("target_account_id"),
                accounts=self._accounts,
                services=self._services,
            )
            if not target:
                target = display_name_for(
                    event.get("actor_id"),
                    accounts=self._accounts,
                    services=self._services,
                )
            if not target:
                target = "Kraken Admin"
            label = _AUDIT_LABELS.get(action, action)
            if details.get("auto_confirmed"):
                label = f"{label} (автоподтверждение)"
            reason = str(details.get("reason") or "")
            if reason:
                label = f"{label} — {reason}"
            values = (
                str(event.get("recorded_at", "")),
                label,
                target,
            )
            for column, value in enumerate(values):
                self.audit.setItem(row, column, QTableWidgetItem(value))

    def _selected_usernames(self) -> list[str]:
        from PyQt6.QtCore import Qt

        rows = sorted({index.row() for index in self.accounts.selectionModel().selectedRows()})
        usernames = []
        for row in rows:
            item = self.accounts.item(row, 0)
            username = "" if item is None else str(item.data(Qt.ItemDataRole.UserRole) or "")
            if username:
                usernames.append(username)
        return usernames

    def _selected_project_id(self) -> str:
        from PyQt6.QtCore import Qt

        item = self.projects.currentItem()
        return "" if item is None else str(item.data(Qt.ItemDataRole.UserRole) or "")

    def _selected_projects(self) -> list[tuple[str, str]]:
        from PyQt6.QtCore import Qt

        if self._services is None:
            return []
        known = {item["project_id"]: str(item["name"]) for item in project_rows(self._services)}
        chosen = []
        for row in sorted(self.projects.row(item) for item in self.projects.selectedItems()):
            item = self.projects.item(row)
            project_id = "" if item is None else str(item.data(Qt.ItemDataRole.UserRole) or "")
            name = known.get(project_id, "")
            if project_id and name:
                chosen.append((project_id, name))
        return chosen

    def _selected_maintainer(self) -> str:
        from PyQt6.QtCore import Qt

        row = self.maintainers.currentRow()
        if row < 0:
            return ""
        item = self.maintainers.item(row, 0)
        return "" if item is None else str(item.data(Qt.ItemDataRole.UserRole) or "")

    def _require_account(self) -> str:
        usernames = self._selected_usernames()
        if len(usernames) != 1:
            self._report("Kraken Admin", "Выберите одну учётную запись.")
            return ""
        return usernames[0]

    def _create_account(self) -> None:
        if self._accounts is None:
            self._report("Kraken Admin", "Сначала откройте server.toml.")
            return
        entered = _account_dialog(self.window)
        if entered is None:
            return
        username, display_name, password = entered
        try:
            create_account(self._accounts, username, display_name, password)
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._report("Не удалось создать учётную запись", exc)
            return
        self.reload()

    def _set_enabled(self, enabled: bool) -> None:
        username = self._require_account()
        if not username or self._accounts is None:
            return
        try:
            set_account_enabled(self._accounts, username, enabled=enabled)
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._report("Не удалось изменить состояние", exc)
            return
        self.reload()

    def _delete_account(self) -> None:
        if self._accounts is None:
            self._report("Kraken Admin", "Сначала откройте server.toml.")
            return
        usernames = self._selected_usernames()
        if not usernames:
            self._report("Kraken Admin", "Выберите учётную запись.")
            return
        from PyQt6.QtWidgets import QMessageBox

        if len(usernames) == 1:
            prompt = (
                f"Удалить учётную запись {usernames[0]}?\n\n"
                "Будут удалены логин, сеансы и проектные роли."
            )
        else:
            prompt = (
                f"Удалить учётные записи ({len(usernames)})?\n\n"
                + "\n".join(usernames)
                + "\n\nБудут удалены логины, сеансы и проектные роли."
            )
        answer = QMessageBox.question(
            self.window,
            "Удалить учётную запись",
            prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        failed: list[str] = []
        for username in usernames:
            try:
                delete_account(self._accounts, username, services=self._services)
            except Exception as exc:  # noqa: BLE001 - UI boundary
                failed.append(f"{username}: {exc}")
        self.reload()
        if failed:
            self._report("Не удалось удалить учётные записи", "\n".join(failed))

    def _delete_project(self) -> None:
        if self._services is None or self._accounts is None:
            self._report("Kraken Admin", "Сначала откройте server.toml.")
            return
        projects = self._selected_projects()
        if not projects:
            self._report("Kraken Admin", "Выберите проект.")
            return
        self.deletion_panel.delete_projects(projects)

    def _reset_password(self) -> None:
        username = self._require_account()
        if not username or self._accounts is None:
            return
        password = _password_dialog(self.window, "Новый пароль")
        if password is None:
            return
        try:
            reset_password(self._accounts, username, password)
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._report("Не удалось сменить пароль", exc)
            return
        self.reload()

    def _revoke_sessions(self) -> None:
        username = self._require_account()
        if not username or self._accounts is None:
            return
        try:
            revoke_sessions(self._accounts, username)
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._report("Не удалось завершить сеансы", exc)
            return
        self.reload()

    def _revoke_maintainer(self) -> None:
        project_id = self._selected_project_id()
        username = self._selected_maintainer()
        if self._services is None or self._accounts is None:
            self._report("Kraken Admin", "Сначала откройте server.toml.")
            return
        if not project_id or not username:
            self._report("Kraken Admin", "Выберите проект и сопровождающего.")
            return
        try:
            revoke_maintainer(self._services, self._accounts, project=project_id, username=username)
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._report("Не удалось снять maintainer", exc)
            return
        self.reload()

    def _report(self, title: str, exc: object) -> None:
        from PyQt6.QtWidgets import QMessageBox

        QMessageBox.warning(self.window, title, str(exc))


def _config_settings():
    from PyQt6.QtCore import QSettings

    return QSettings("Kraken", "KrakenAdmin")


def _account_dialog(parent):
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLineEdit, QMessageBox

    dialog = QDialog(parent)
    dialog.setWindowTitle("Новая учётная запись")
    form = QFormLayout(dialog)
    username = QLineEdit(dialog)
    display_name = QLineEdit(dialog)
    password = QLineEdit(dialog)
    password.setEchoMode(QLineEdit.EchoMode.Password)
    confirmation = QLineEdit(dialog)
    confirmation.setEchoMode(QLineEdit.EchoMode.Password)
    form.addRow("Логин", username)
    form.addRow("Отображаемое имя", display_name)
    form.addRow("Пароль", password)
    form.addRow("Повтор пароля", confirmation)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    if not username.text().strip() or not display_name.text().strip():
        QMessageBox.warning(parent, "Kraken Admin", "Укажите логин и отображаемое имя.")
        return None
    if password.text() != confirmation.text() or not password.text():
        QMessageBox.warning(parent, "Kraken Admin", "Пароли не совпадают.")
        return None
    return username.text().strip(), display_name.text().strip(), password.text()


def _password_dialog(parent, title: str) -> str | None:
    from PyQt6.QtWidgets import QInputDialog, QLineEdit, QMessageBox

    password, accepted = QInputDialog.getText(parent, title, "Пароль:", QLineEdit.EchoMode.Password)
    if not accepted or not password:
        return None
    confirmation, accepted = QInputDialog.getText(parent, title, "Повтор пароля:", QLineEdit.EchoMode.Password)
    if not accepted:
        return None
    if password != confirmation:
        QMessageBox.warning(parent, "Kraken Admin", "Пароли не совпадают.")
        return None
    return password
