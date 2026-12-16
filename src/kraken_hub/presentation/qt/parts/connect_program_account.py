"""manager_app: connect program account."""

from __future__ import annotations

from kraken_hub.presentation.qt.parts.connect_saved_server import (
    _configure_administration_page,
    _sign_in_program_account,
)
from kraken_hub.presentation.qt.parts.session_summary import refresh_shell_session_summary


class ConnectProgramAccountMixin:
    def open_preferences(self) -> None:
        from PyQt6.QtWidgets import QMessageBox

        from kraken_hub.presentation.qt.preferences_dialog import ProgramPreferencesDialog

        dialog = ProgramPreferencesDialog(self.shell)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        try:
            self._connect_program_account()
        except Exception as exc:  # noqa: BLE001 - UI boundary reports connection failures
            QMessageBox.warning(self.shell, "Не удалось подключиться к серверу", str(exc))
            return
        _configure_administration_page(self.shell, self.service, self.session)
        self.refresh_projects()
        refresh_shell_session_summary(self.shell, self.session, self.service, getattr(self, "_remote_status", ""))

    def _connect_program_account(self) -> None:
        from kraken_core.settings import QSettings

        from kraken_hub.presentation.qt.preferences_dialog import default_program_account, program_server_url

        if not self.service.supports_server_connection:
            raise ValueError("Подключение к Kraken Server недоступно в этой сборке")
        settings = QSettings("Kraken", "KrakenHub")
        account = default_program_account(settings)
        url = program_server_url(settings)
        current = self.service.server_connection
        if (
            current is not None
            and account is None
            and (not url or str(getattr(current, "base_url", "")).rstrip("/") == url)
        ):
            return
        if account is None or not url:
            raise ValueError("Укажите адрес сервера и учётную запись по умолчанию в меню Вид → Настройки.")
        same_account = (
            current is not None
            and str(getattr(current, "base_url", "")).rstrip("/") == url
            and str(current.account_subject) == account.username
        )
        if same_account:
            return
        _sign_in_program_account(
            self.service,
            url,
            account,
            principal=self.session.principal,
        )
