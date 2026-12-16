"""Program-wide preferences: server address and the default account."""

from __future__ import annotations

import json
from dataclasses import dataclass
from uuid import uuid4

from PyQt6.QtCore import Qt
from kraken_core.settings import QSettings
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kraken_hub.infrastructure.credentials.secret_store import KeyringSecretStore

SETTINGS_ORGANIZATION = "Kraken"
SETTINGS_APPLICATION = "KrakenHub"
SERVER_URL_KEY = "server/url"
LAST_SERVER_USERNAME_KEY = "login/server_username"
LAST_DOMAIN_USERNAME_KEY = "login/domain_username"
ACCOUNTS_KEY = "accounts/catalog"
_SECRET_SERVICE = "Kraken.Hub.ProgramAccounts"

ACCOUNT_PROVIDERS = (
    ("local", "Учётная запись Kraken"),
    ("gitlab", "GitLab-токен"),
)
PROVIDER_LABELS = dict(ACCOUNT_PROVIDERS)


@dataclass(frozen=True, slots=True)
class ProgramAccount:
    account_id: str
    provider: str
    username: str
    display_name: str
    secret: str
    is_default: bool

    def label(self) -> str:
        kind = PROVIDER_LABELS.get(self.provider, self.provider)
        mark = " · по умолчанию" if self.is_default else ""
        name = self.display_name or self.username
        return f"{kind}: {name}{mark}"


def program_settings() -> QSettings:
    return QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)


def program_secret_store() -> KeyringSecretStore:
    return KeyringSecretStore(_SECRET_SERVICE)


def program_server_url(settings: QSettings | None = None) -> str:
    source = settings or program_settings()
    return str(source.value(SERVER_URL_KEY, "") or "").strip().rstrip("/")


def save_program_server_url(url: str, settings: QSettings | None = None) -> None:
    source = settings or program_settings()
    source.setValue(SERVER_URL_KEY, url.strip().rstrip("/"))


_LAST_LOGIN_KEYS = {
    "server": LAST_SERVER_USERNAME_KEY,
    "domain": LAST_DOMAIN_USERNAME_KEY,
}


def last_login_username(kind: str, settings: QSettings | None = None) -> str:
    """Последний введённый логин вкладки ``server`` или ``domain``."""
    source = settings or program_settings()
    return str(source.value(_LAST_LOGIN_KEYS[kind], "") or "").strip()


def save_last_login_username(kind: str, username: str, settings: QSettings | None = None) -> None:
    """Запоминает непустой логин вкладки ``server`` или ``domain``."""
    cleaned = username.strip()
    if not cleaned:
        return
    source = settings or program_settings()
    source.setValue(_LAST_LOGIN_KEYS[kind], cleaned)


def load_program_accounts(
    settings: QSettings | None = None,
    secrets: KeyringSecretStore | None = None,
) -> list[ProgramAccount]:
    source = settings or program_settings()
    store = secrets or program_secret_store()
    payload = _read_account_catalog(source)
    accounts: list[ProgramAccount] = []
    migrated = False
    for item in payload:
        provider = str(item.get("provider", ""))
        username = str(item.get("username", "")).strip()
        account_id = str(item.get("account_id") or "")
        if provider not in PROVIDER_LABELS or not username or not account_id:
            continue
        legacy_secret = str(item.get("secret") or "")
        stored = _read_secret(store, account_id)
        if legacy_secret:
            if legacy_secret != stored:
                store.set(account_id, legacy_secret.encode("utf-8"))
            stored = legacy_secret
            migrated = True
        if not stored:
            continue
        accounts.append(
            ProgramAccount(
                account_id=account_id,
                provider=provider,
                username=username,
                display_name=str(item.get("display_name") or username).strip(),
                secret=stored,
                is_default=bool(item.get("is_default")),
            )
        )
    accounts = _single_default(accounts)
    if migrated:
        save_program_accounts(accounts, source, store)
    return accounts


def save_program_accounts(
    accounts: list[ProgramAccount],
    settings: QSettings | None = None,
    secrets: KeyringSecretStore | None = None,
) -> None:
    source = settings or program_settings()
    store = secrets or program_secret_store()
    previous_ids = {
        str(item.get("account_id") or "")
        for item in _read_account_catalog(source)
        if str(item.get("account_id") or "")
    }
    normalized = _single_default(accounts)
    for account in normalized:
        if not account.secret:
            raise ValueError("У учётной записи нет пароля или токена")
        store.set(account.account_id, account.secret.encode("utf-8"))
    kept = {account.account_id for account in normalized}
    for account_id in previous_ids - kept:
        store.delete(account_id)
    payload = [
        {
            "account_id": account.account_id,
            "provider": account.provider,
            "username": account.username,
            "display_name": account.display_name,
            "is_default": account.is_default,
        }
        for account in normalized
    ]
    source.setValue(ACCOUNTS_KEY, json.dumps(payload, ensure_ascii=False))


def _read_account_catalog(settings: QSettings) -> list[dict]:
    raw = settings.value(ACCOUNTS_KEY, "")
    text = raw if isinstance(raw, str) else ""
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _read_secret(store: KeyringSecretStore, account_id: str) -> str:
    raw = store.get(account_id)
    if raw is None:
        return ""
    return raw.decode("utf-8")


def default_program_account(settings: QSettings | None = None) -> ProgramAccount | None:
    accounts = load_program_accounts(settings)
    for account in accounts:
        if account.is_default:
            return account
    return accounts[0] if accounts else None


def _single_default(accounts: list[ProgramAccount]) -> list[ProgramAccount]:
    if not accounts:
        return []
    chosen = next((account.account_id for account in accounts if account.is_default), accounts[0].account_id)
    return [
        ProgramAccount(
            account.account_id,
            account.provider,
            account.username,
            account.display_name,
            account.secret,
            account.account_id == chosen,
        )
        for account in accounts
    ]


def _confirm_integrity_reset(
    parent: QWidget | None,
    settings: QSettings,
    registry_path,
    settings_problems: list[str],
    settings_keys: list[str],
    registry_problems: list[str],
) -> bool:
    """Показывает найденные повреждения и предлагает сброс; возвращает True, если сброс выполнен."""
    from kraken_hub.infrastructure.settings_integrity import (
        reset_hub_settings,
        reset_plugin_registry,
        settings_backup_note,
    )

    if settings_problems and registry_problems:
        header = "Обнаружены проблемы в настройках и реестре плагинов:"
    elif registry_problems:
        header = "Обнаружены проблемы в реестре плагинов:"
    else:
        header = "Обнаружены проблемы в настройках:"
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Проверка настроек")
    box.setText(header + "\n\n" + "\n".join(f"— {problem}" for problem in settings_problems + registry_problems))
    notes = ["Сброс затронет только повреждённые значения, остальные останутся."]
    if settings_problems:
        notes.append(settings_backup_note(settings, settings_keys))
    if registry_problems:
        notes.append(
            "Файл реестра плагинов будет сохранён рядом с собой, а Hub создаст новый при старте агента."
        )
    box.setInformativeText(" ".join(notes))
    reset_button = box.addButton("Сбросить", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Оставить", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    if box.clickedButton() is not reset_button:
        return False
    # Каждую сторону сбрасываем отдельно: сбой диска на одной не должен
    # выглядеть как отказ всего сброса, когда вторая уже исправлена.
    settings_error: str | None = None
    registry_error: str | None = None
    if settings_problems:
        try:
            reset_hub_settings(settings, settings_keys)
        except OSError as exc:
            settings_error = exc.strerror or str(exc)
    if registry_problems:
        try:
            reset_plugin_registry(registry_path)
        except OSError as exc:
            registry_error = exc.strerror or str(exc)
    if settings_error is not None or registry_error is not None:
        if settings_error is None and registry_error is not None and settings_problems:
            message = f"Настройки сброшены, реестр плагинов — нет: {registry_error}"
        elif registry_error is None and settings_error is not None and registry_problems:
            message = f"Реестр плагинов сброшен, настройки — нет: {settings_error}"
        else:
            reason = settings_error if settings_error is not None else registry_error
            message = f"Не удалось выполнить сброс: {reason}"
        # Сбой диска не должен ронять запуск: сообщаем причину и продолжаем как при «Оставить».
        QMessageBox.critical(parent, "Проверка настроек", message)
        return False
    return True


def check_program_integrity(parent: QWidget | None = None) -> bool:
    """Проверяет настройки и реестр плагинов; при повреждениях предлагает сброс к значениям по умолчанию.

    Вызывается на старте Hub до появления окна входа; возвращает True, если
    были найдены повреждения.
    """
    from kraken_hub.infrastructure.settings_integrity import (
        default_plugin_registry_path,
        validate_hub_settings,
        validate_plugin_registry,
    )

    settings = program_settings()
    registry_path = default_plugin_registry_path()
    settings_problems, settings_keys = validate_hub_settings(settings)
    registry_problems = validate_plugin_registry(registry_path)
    if not settings_problems and not registry_problems:
        return False
    _confirm_integrity_reset(
        parent, settings, registry_path, settings_problems, settings_keys, registry_problems
    )
    return True


class ProgramPreferencesDialog(QDialog):
    """Preferences window: a page list on the left and the selected page on the right."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("programPreferences")
        self.setWindowTitle("Настройки")
        self.resize(860, 560)
        self._settings = program_settings()
        self._accounts = load_program_accounts(self._settings)

        root = QVBoxLayout(self)
        body = QHBoxLayout()
        self._pages = QTreeWidget(self)
        self._pages.setObjectName("preferencePages")
        self._pages.setHeaderHidden(True)
        self._pages.setFixedWidth(220)
        storage_item = QTreeWidgetItem(["Хранение"])
        account_item = QTreeWidgetItem(["Учетная запись"])
        theme_item = QTreeWidgetItem(["Тема"])
        self._pages.addTopLevelItem(storage_item)
        self._pages.addTopLevelItem(account_item)
        self._pages.addTopLevelItem(theme_item)
        self._pages.addTopLevelItem(QTreeWidgetItem(["Вычисления на этом ПК"]))
        body.addWidget(self._pages)

        content = QVBoxLayout()
        self._title = QLabel("Хранение")
        self._title.setObjectName("preferenceTitle")
        content.addWidget(self._title)
        self._stack = QStackedWidget(self)
        self._stack.addWidget(self._build_storage_page())
        self._stack.addWidget(self._build_account_page())
        self._stack.addWidget(self._build_theme_page())
        compute_page = QWidget(self)
        compute_layout = QVBoxLayout(compute_page)
        for plugin_id, name in (("contour", "Contour"), ("neuralimage", "NeuralImage")):
            button = QPushButton(f"{name} — ресурсы и автозапуск…")
            button.clicked.connect(lambda _, plugin=plugin_id: self._open_compute_profile(plugin))
            compute_layout.addWidget(button)
        compute_layout.addStretch(1)
        self._stack.addWidget(compute_page)
        content.addWidget(self._stack, 1)
        body.addLayout(content, 1)
        root.addLayout(body, 1)

        buttons = QDialogButtonBox(self)
        buttons.addButton(QDialogButtonBox.StandardButton.Ok)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        apply_button = buttons.addButton(QDialogButtonBox.StandardButton.Apply)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("OK")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        apply_button.setText("Применить")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        apply_button.clicked.connect(self._apply)
        integrity_button = buttons.addButton("Проверить корректность…", QDialogButtonBox.ButtonRole.ActionRole)
        integrity_button.clicked.connect(self._check_integrity)
        root.addWidget(buttons)

        self._pages.currentItemChanged.connect(self._show_page)
        self._pages.setCurrentItem(storage_item)
        self._refresh_accounts()

    def _open_compute_profile(self, plugin_id):
        from kraken_agent.__main__ import _default_data_dir
        from kraken_hub.presentation.qt.compute_profile_dialog import ComputeProfileDialog

        try:
            dialog = ComputeProfileDialog(plugin_id, _default_data_dir(), self._server_url.text().strip(), self)
            dialog.exec()
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Профиль вычислений", str(exc))

    def _build_theme_page(self) -> QWidget:
        from kraken_core.theme import THEME_SYSTEM, normalize_theme

        page = QWidget(self)
        form = QFormLayout(page)
        self._theme = QComboBox(page)
        self._theme.setObjectName("preferenceTheme")
        for label, value in (("Как в системе", "system"), ("Светлая", "light"), ("Темная", "dark")):
            self._theme.addItem(label, value)
        selected = normalize_theme(str(self._settings.value("appearance/theme", THEME_SYSTEM)))
        self._theme.setCurrentIndex(self._theme.findData(selected))
        form.addRow("Тема", self._theme)
        return page

    def _build_storage_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        group = QGroupBox("Сервер", page)
        form = QFormLayout(group)
        self._server_url = QLineEdit(program_server_url(self._settings), group)
        self._server_url.setObjectName("preferenceServerUrl")
        self._server_url.setPlaceholderText("http://127.0.0.1:8080")
        form.addRow("Адрес сервера", self._server_url)
        layout.addWidget(group)
        hint = QLabel(
            "Адрес относится ко всей программе и используется при создании сетевого проекта.",
            page,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addStretch(1)
        return page

    def _build_account_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        group = QGroupBox("Учётные записи", page)
        group_layout = QVBoxLayout(group)
        self._account_list = QListWidget(group)
        self._account_list.setObjectName("preferenceAccounts")
        group_layout.addWidget(self._account_list)
        actions = QHBoxLayout()
        add_button = QPushButton("Добавить…", group)
        create_button = QPushButton("Создать на сервере…", group)
        remove_button = QPushButton("Удалить", group)
        default_button = QPushButton("Сделать по умолчанию", group)
        add_button.clicked.connect(self._add_account)
        create_button.clicked.connect(self._create_account_on_server)
        remove_button.clicked.connect(self._remove_account)
        default_button.clicked.connect(self._make_default)
        actions.addWidget(add_button)
        actions.addWidget(create_button)
        actions.addWidget(remove_button)
        actions.addWidget(default_button)
        actions.addStretch(1)
        group_layout.addLayout(actions)
        layout.addWidget(group, 1)
        hint = QLabel(
            "Доменные пользователи вводят доменный логин и пароль — аккаунт создаётся на сервере при первом входе. "
            "Серверные учётные записи (пользователи вне локальной сети) создаются в окне входа на вкладке "
            "«Серверная учётная запись» («Создать и войти») или кнопкой «Создать на сервере…».",
            page,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return page

    def _show_page(self, current: QTreeWidgetItem | None, _previous: QTreeWidgetItem | None) -> None:
        if current is None:
            return
        index = self._pages.indexOfTopLevelItem(current)
        self._stack.setCurrentIndex(index)
        self._title.setText(current.text(0))

    def _refresh_accounts(self) -> None:
        self._account_list.clear()
        for account in self._accounts:
            item = QListWidgetItem(account.label())
            item.setData(Qt.ItemDataRole.UserRole, account.account_id)
            self._account_list.addItem(item)

    def _selected_account_id(self) -> str:
        item = self._account_list.currentItem()
        if item is None:
            return ""
        return str(item.data(Qt.ItemDataRole.UserRole) or "")

    def _add_account(self) -> None:
        account = _AccountEditorDialog.edit(self)
        if account is None:
            return
        self._accounts.append(account)
        self._accounts = _single_default(self._accounts)
        self._refresh_accounts()

    def _create_account_on_server(self) -> None:
        account = _AccountEditorDialog.edit(self)
        if account is None:
            return
        if account.provider != "local":
            QMessageBox.warning(self, "Учётная запись", "Создаётся только локальная учётная запись")
            return
        try:
            url = self._validated_url()
        except ValueError as exc:
            QMessageBox.warning(self, "Настройки", str(exc))
            return
        if not url:
            QMessageBox.warning(self, "Настройки", "Сначала укажите адрес сервера")
            return
        from kraken_hub.infrastructure.remote.client import RemoteServerError, RemoteServerProjectService

        try:
            RemoteServerProjectService.register_local(
                url,
                username=account.username,
                password=account.secret,
                display_name=account.display_name,
            )
        except RemoteServerError as exc:
            QMessageBox.warning(self, "Настройки", str(exc))
            return
        self._accounts.append(account)
        self._accounts = _single_default(self._accounts)
        self._refresh_accounts()
        QMessageBox.information(self, "Учётная запись", "Учётная запись создана на сервере")

    def _remove_account(self) -> None:
        account_id = self._selected_account_id()
        if not account_id:
            return
        self._accounts = [account for account in self._accounts if account.account_id != account_id]
        self._accounts = _single_default(self._accounts)
        self._refresh_accounts()

    def _make_default(self) -> None:
        account_id = self._selected_account_id()
        if not account_id:
            return
        self._accounts = [
            ProgramAccount(
                account.account_id,
                account.provider,
                account.username,
                account.display_name,
                account.secret,
                account.account_id == account_id,
            )
            for account in self._accounts
        ]
        self._refresh_accounts()

    def _validated_url(self) -> str:
        url = self._server_url.text().strip().rstrip("/")
        if url and not url.startswith(("http://", "https://")):
            raise ValueError("Адрес сервера должен начинаться с http:// или https://")
        return url

    def _apply(self) -> bool:
        try:
            url = self._validated_url()
        except ValueError as exc:
            QMessageBox.warning(self, "Настройки", str(exc))
            return False
        save_program_server_url(url, self._settings)
        save_program_accounts(self._accounts, self._settings)
        from kraken_core.theme import apply_app_theme

        theme = str(self._theme.currentData())
        self._settings.setValue("appearance/theme", theme)
        apply_app_theme(theme)
        self._accounts = load_program_accounts(self._settings)
        self._refresh_accounts()
        return True

    def _check_integrity(self) -> None:
        from kraken_hub.infrastructure.settings_integrity import (
            default_plugin_registry_path,
            validate_hub_settings,
            validate_plugin_registry,
        )

        registry_path = default_plugin_registry_path()
        settings_problems, settings_keys = validate_hub_settings(self._settings)
        registry_problems = validate_plugin_registry(registry_path)
        if not settings_problems and not registry_problems:
            QMessageBox.information(self, "Проверка корректности", "Ошибок в настройках и реестре плагинов не найдено.")
            return
        if _confirm_integrity_reset(
            self, self._settings, registry_path, settings_problems, settings_keys, registry_problems
        ):
            self._reload_after_reset()

    def _reload_after_reset(self) -> None:
        from kraken_core.theme import THEME_SYSTEM, normalize_theme

        self._server_url.setText(program_server_url(self._settings))
        theme = normalize_theme(str(self._settings.value("appearance/theme", THEME_SYSTEM)))
        index = self._theme.findData(theme)
        self._theme.setCurrentIndex(max(0, index))
        self._accounts = load_program_accounts(self._settings)
        self._refresh_accounts()

    def _accept(self) -> None:
        if self._apply():
            self.accept()


class _AccountEditorDialog(QDialog):
    def __init__(self, parent: QWidget | None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Учётная запись")
        form = QFormLayout(self)
        self._provider = QComboBox(self)
        for key, label in ACCOUNT_PROVIDERS:
            self._provider.addItem(label, key)
        self._username = QLineEdit(self)
        self._display_name = QLineEdit(self)
        self._secret = QLineEdit(self)
        self._secret.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("Тип", self._provider)
        form.addRow("Логин", self._username)
        form.addRow("Отображаемое имя", self._display_name)
        form.addRow("Пароль или токен", self._secret)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_account)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._provider.currentIndexChanged.connect(self._update_secret_hint)
        self._update_secret_hint()
        self.account: ProgramAccount | None = None

    def _update_secret_hint(self) -> None:
        local = self._provider.currentData() == "local"
        self._secret.setPlaceholderText("Пароль" if local else "GitLab access token")

    def _accept_account(self) -> None:
        username = self._username.text().strip()
        secret = self._secret.text()
        if not username or not secret:
            QMessageBox.warning(self, "Учётная запись", "Укажите логин и пароль или токен")
            return
        display_name = self._display_name.text().strip() or username
        self.account = ProgramAccount(
            account_id=str(uuid4()),
            provider=str(self._provider.currentData()),
            username=username,
            display_name=display_name,
            secret=secret,
            is_default=False,
        )
        self.accept()

    @classmethod
    def edit(cls, parent: QWidget | None) -> ProgramAccount | None:
        dialog = cls(parent)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.account
