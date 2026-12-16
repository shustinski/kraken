"""Внизу окна Hub всегда видно, под какой учётной записью работает сотрудник.

Подпись показывает локальный вход и аккаунт на сервере и обновляется при
подключении к серверу, завершении серверной сессии (``auth_expired``) и
отключении. Проверяются три слоя: чистый формат текста, отрисовка в ярлыке
статус-бара и обновление контроллером через существующий канал статусов.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QLabel  # noqa: E402

from kraken_hub.presentation.qt.parts.session_summary import (  # noqa: E402
    format_session_summary,
    refresh_shell_session_summary,
)
from kraken_manager.presentation.qt import ProjectManagerShell  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _connection(url="http://172.20.1.28:8080", subject="shustinsky.m.a", display_name="Шустинский М.А."):
    return SimpleNamespace(base_url=url, account_subject=subject, account_display_name=display_name)


# --- 1. Формат текста (без GUI) -------------------------------------------------


def test_format_local_only_names_the_local_account():
    text = format_session_summary("mark", None, "")
    assert "Локальный вход" in text
    assert "mark" in text
    # Без сервера не должно упоминаться ничего о сервере.
    assert "Сервер" not in text


def test_format_local_plus_server_shows_both_accounts_and_url():
    text = format_session_summary("mark", _connection(), "synchronized")
    assert "Локальный вход: mark" in text
    assert "Сервер" in text
    # Для сервера используется отображаемое имя удалённой учётной записи.
    assert "Шустинский М.А." in text
    assert "http://172.20.1.28:8080" in text


def test_format_server_falls_back_to_subject_without_display_name():
    connection = SimpleNamespace(base_url="http://srv:8080", account_subject="srv-user", account_display_name="")
    text = format_session_summary("mark", connection, "synchronized")
    assert "srv-user" in text
    assert "http://srv:8080" in text


def test_format_auth_expired_marks_server_session_finished():
    text = format_session_summary("mark", _connection(), "auth_expired")
    assert "сессия завершена" in text
    # Локальный вход остаётся видимым — сотрудник не теряет локальную учётку.
    assert "Локальный вход: mark" in text


# --- 2. Отрисовка в ярлыке статус-бара -----------------------------------------


def test_shell_renders_local_only_summary(qapp):
    shell = ProjectManagerShell()
    shell.show()
    refresh_shell_session_summary(shell, SimpleNamespace(principal=SimpleNamespace(display_name="mark")),
                                  SimpleNamespace(server_connection=None), "")
    label = shell.findChild(QLabel, "sessionSummary")
    assert label is not None and label.isVisible()
    assert "Локальный вход" in label.text()
    assert "mark" in label.text()
    assert "Сервер" not in label.text()


def test_shell_renders_local_plus_server_summary(qapp):
    shell = ProjectManagerShell()
    shell.show()
    refresh_shell_session_summary(
        shell,
        SimpleNamespace(principal=SimpleNamespace(display_name="mark")),
        SimpleNamespace(server_connection=_connection()),
        "synchronized",
    )
    label = shell.findChild(QLabel, "sessionSummary")
    assert "Локальный вход" in label.text()
    assert "mark" in label.text()
    assert "Сервер" in label.text()
    assert "Шустинский М.А." in label.text()
    assert "http://172.20.1.28:8080" in label.text()


def test_shell_renders_auth_expired_summary(qapp):
    shell = ProjectManagerShell()
    shell.show()
    refresh_shell_session_summary(
        shell,
        SimpleNamespace(principal=SimpleNamespace(display_name="mark")),
        SimpleNamespace(server_connection=_connection()),
        "auth_expired",
    )
    label = shell.findChild(QLabel, "sessionSummary")
    assert "сессия завершена" in label.text()


def test_summary_label_stays_clickable_to_profile(qapp):
    # Ссылка на профиль должна сохраниться на строке локального входа.
    shell = ProjectManagerShell()
    shell.show()
    refresh_shell_session_summary(
        shell,
        SimpleNamespace(principal=SimpleNamespace(display_name="mark")),
        SimpleNamespace(server_connection=_connection()),
        "synchronized",
    )
    label = shell.findChild(QLabel, "sessionSummary")
    assert '<a href="profile">' in label.text()


# --- 3. Контроллер обновляет подпись через существующий канал статусов ----------


class _RecordingShell:
    def __init__(self):
        self.summaries: list[str] = []

    def set_session_summary(self, text):
        self.summaries.append(text)


class _Controller:
    """Минимальная заглушка: только то, что трогает наблюдатель статусов."""

    from kraken_hub.presentation.qt.parts.poll_agent_jobs import PollAgentJobsMixin as _Mixin

    _on_remote_status = _Mixin._on_remote_status

    def __init__(self, connection, status="offline"):
        self.shell = _RecordingShell()
        self.session = SimpleNamespace(principal=SimpleNamespace(display_name="mark"))
        self.service = SimpleNamespace(server_connection=connection)
        self._change_bus = None
        self._remote_status = status

    def _prompt_relogin(self):
        # auth_expired в тесте не должен открывать диалог.
        return None


def _texts(controller):
    return controller.shell.summaries


def test_status_synchronized_updates_summary_with_server():
    controller = _Controller(_connection())
    controller._on_remote_status("synchronized")
    assert _texts(controller), "переход статуса обязан обновить подпись"
    latest = _texts(controller)[-1]
    assert "Локальный вход: mark" in latest
    assert "Сервер" in latest
    assert "http://172.20.1.28:8080" in latest


def test_auth_expired_status_marks_session_finished():
    controller = _Controller(_connection())
    controller._on_remote_status("auth_expired")
    latest = _texts(controller)[-1]
    assert "сессия завершена" in latest


def test_disconnect_removes_server_from_summary():
    # После отключения сервер пропал из соединения, статус стал офлайн.
    controller = _Controller(None, status="auth_expired")
    controller._on_remote_status("offline")
    latest = _texts(controller)[-1]
    assert "Сервер" not in latest
    assert "Локальный вход: mark" in latest
