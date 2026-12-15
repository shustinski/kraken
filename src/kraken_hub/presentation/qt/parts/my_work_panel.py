"""manager_app: my work panel."""
from __future__ import annotations
from typing import TYPE_CHECKING
from pathlib import Path
from uuid import uuid4
from kraken_manager.domain.identity import Permission
from kraken_manager.application.results import UserSession as DesktopSession
from kraken_hub.application.workspace import ProjectWorkspaceService
from kraken_hub.application.remote_error import RemoteServerError
from kraken_manager.presentation.qt.text_bounds import TABLE_ROW_HEIGHT_LIMIT, bounded_popup_text
from kraken_hub.presentation.qt.parts.gateway_job import _file_work_job_ids


def _principal_ids_for_work(service: object, session: DesktopSession) -> set[str]:
    principals = (getattr(session, "principal", None),)
    remote = getattr(service, "remote", None)
    if remote is not None:
        principals += (getattr(getattr(remote, "auth", None), "principal", None),)
    return {
        str(principal.id)
        for principal in principals
        if principal is not None and getattr(principal, "id", None)
    }

def _catalog_projects(service: object) -> tuple[object, ...] | None:
    list_projects = getattr(service, "list_projects", None)
    if not callable(list_projects):
        return None
    return tuple(list_projects(include_archived=True))


def _load_on_first_show(host, load) -> None:
    from PyQt6.QtCore import QEvent, QObject

    class _FirstShow(QObject):
        def __init__(self) -> None:
            super().__init__(host)
            self._loaded = False
            host.installEventFilter(self)

        def eventFilter(self, watched, event) -> bool:
            if watched is host and not self._loaded and event.type() == QEvent.Type.Show:
                self._loaded = True
                load()
            return False

    host._load_on_first_show = _FirstShow()


def _refresh_while_visible(host, load):
    """Return a refresh hook that reads only while ``host`` is shown.

    Background callers (agent follow-up, live wakes) call the hook freely; a
    hidden panel just remembers it is stale and loads once on its next show.
    """
    from PyQt6.QtCore import QEvent, QObject

    class _VisibleRefresh(QObject):
        def __init__(self) -> None:
            super().__init__(host)
            self._stale = True
            self._stale_all = True
            self._stale_projects: set[str] = set()
            host.installEventFilter(self)

        def eventFilter(self, watched, event) -> bool:
            if watched is host and self._stale and event.type() == QEvent.Type.Show:
                self._stale = False
                projects = None if self._stale_all else tuple(self._stale_projects)
                self._stale_all = False
                self._stale_projects.clear()
                load(projects)
            return False

        def request(self, project_id: str | None = None) -> None:
            if host.isVisible():
                self._stale = False
                load(None if project_id is None else (str(project_id),))
            else:
                self._stale = True
                if project_id is None:
                    self._stale_all = True
                    self._stale_projects.clear()
                elif not self._stale_all:
                    self._stale_projects.add(str(project_id))

    host._refresh_while_visible = _VisibleRefresh()
    return host._refresh_while_visible.request


def _call_with_projects(method, projects: tuple[object, ...] | None):
    if projects is None:
        return method()
    try:
        return method(projects=projects)
    except TypeError as exc:
        if not exc.args or "unexpected keyword argument 'projects'" not in str(exc):
            raise
        return method()


def _my_work_panel(
    service: ProjectWorkspaceService,
    session: DesktopSession,
    controller: DesktopController,
):
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtWidgets import (
        QAbstractItemView,
        QCheckBox,
        QFileDialog,
        QHBoxLayout,
        QHeaderView,
        QInputDialog,
        QLabel,
        QMessageBox,
        QPushButton,
        QProgressBar,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    host = QWidget()
    layout = QVBoxLayout(host)
    actions = QHBoxLayout()
    refresh_button = QPushButton("Обновить")
    launch_button = QPushButton("Запустить плагин")
    actions.addWidget(refresh_button)
    actions.addWidget(launch_button)
    issued_only = QCheckBox("Выданные мной")
    actions.addWidget(issued_only)
    actions.addStretch(1)
    layout.addLayout(actions)
    load_error = QLabel(host)
    load_error.setWordWrap(True)
    load_error.setTextFormat(Qt.TextFormat.PlainText)
    load_error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    load_error.hide()
    layout.addWidget(load_error)
    headers = (
        "Тип",
        "Проект",
        "Слой",
        "Исполнитель",
        "Состояние",
        "Срок / обновление",
        "Кадры / прогресс",
        "Действия",
    )
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setWordWrap(True)
    table.setTextElideMode(Qt.TextElideMode.ElideRight)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.verticalHeader().setDefaultSectionSize(36)
    header = table.horizontalHeader()
    header.setStretchLastSection(False)
    header.setMinimumSectionSize(72)
    header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    for index, label in enumerate(headers):
        item = table.horizontalHeaderItem(index)
        if item is not None:
            item.setToolTip(label)
    layout.addWidget(table, 1)
    row_work: list[tuple[str, object]] = []

    def filter_issued() -> None:
        principals = _principal_ids_for_work(service, session)
        for row, (_kind, work) in enumerate(row_work):
            hidden = issued_only.isChecked() and str(getattr(work, "created_by", "")) not in principals
            table.setRowHidden(row, hidden)
        if table.currentRow() >= 0 and table.isRowHidden(table.currentRow()):
            table.setCurrentCell(-1, -1)

    issued_only.toggled.connect(filter_issued)

    review_states = {
        "draft": "Черновик",
        "issued": "Выдано на проверку",
        "partially_returned": "Возвращено частично",
        "awaiting_acceptance": "Ожидает принятия",
        "completed": "Завершено",
        "changes_requested": "На доработке",
        "cancelled": "Отменено",
    }
    job_states = {
        "queued": "В очереди",
        "staging": "Подготовка файлов",
        "running": "Выполняется",
        "waiting_for_user": "Ожидает пользователя",
        "importing": "Импорт результата",
        "partial": "Частичный результат",
        "succeeded": "Завершено",
        "failed": "Ошибка",
        "cancelled": "Отменено",
        "awaiting_authorization": "Ожидает разрешения",
        "recovery_required": "Требуется восстановление",
    }

    exporting_batches = set()

    def repeat_export(batch) -> None:
        from datetime import datetime
        from functools import partial
        from kraken_hub.presentation.qt.parts.send_selection_review import _run_issue_io

        if batch.id in exporting_batches:
            return
        parent = QFileDialog.getExistingDirectory(host, "Каталог для повторной выгрузки")
        if not parent:
            return
        destination = Path(parent) / ("Проверка_" + datetime.now().strftime("%d.%m.%Y %H-%M-%S.%f"))
        exporting_batches.add(batch.id)
        try:
            export = partial(
                service.export_review_batch, principal=session.principal,
                batch=batch,
                destination=destination,
                idempotency_key=str(uuid4()),
            )
            _run_issue_io(
                controller, str(destination), export, title="Выгрузка пакета", report_progress=True,
                modality=Qt.WindowModality.NonModal,
            )
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось выгрузить пакет", str(exc))
            return
        finally:
            exporting_batches.discard(batch.id)
        QMessageBox.information(host, "Пакет выгружен", str(destination))
        refresh()

    def accept(batch) -> None:
        identifiers = service.review_candidate_version_ids(batch)
        question = (
            f"Принять проверку и использовать исправленные файлы ({len(identifiers)})?"
            if identifiers else "Принять проверку без изменений в файлах?"
        )
        if QMessageBox.question(
            host,
            "Принять результат",
            question,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            service.accept_review(
                principal=session.principal,
                batch=batch,
                candidate_version_ids=identifiers,
                idempotency_key=str(uuid4()),
            )
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось принять результат", str(exc))
        refresh()

    def request_changes(batch) -> None:
        reason, accepted = QInputDialog.getMultiLineText(
            host,
            "На доработку",
            "Причина (обязательно):",
        )
        if not accepted:
            return
        if not reason.strip():
            QMessageBox.warning(host, "Причина не указана", "Укажите причину возврата.")
            return
        try:
            service.request_review_changes(
                principal=session.principal,
                batch=batch,
                reason=reason,
                idempotency_key=str(uuid4()),
            )
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось вернуть на доработку", str(exc))
        refresh()

    def cancel(batch) -> None:
        if QMessageBox.question(
            host,
            "Отменить проверку",
            "Отменить это задание на проверку?",
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            service.cancel_review_batch(
                principal=session.principal,
                batch=batch,
                idempotency_key=str(uuid4()),
            )
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось отменить проверку", str(exc))
        refresh()

    def cancel_job(job) -> None:
        if QMessageBox.question(
            host,
            "Отменить задание",
            "Отменить выполнение задания плагина?",
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            controller.cancel_agent_job(job)
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось отменить задание", str(exc))
        refresh()

    def retry_job(job) -> None:
        try:
            controller.retry_agent_job(job)
        except Exception as exc:
            QMessageBox.warning(
                host,
                "Не удалось повторить задание",
                str(exc),
            )
        refresh()

    def create_failed_job_task(job) -> None:
        from kraken_hub.presentation.qt.failed_job_intake import FailedJobIntakeDialog

        dialogs = getattr(host, "_failed_job_intakes", None)
        if dialogs is None:
            dialogs = host._failed_job_intakes = {}
        job_id = str(job.id)
        dialog = dialogs.get(job_id)
        if dialog is None:
            dialog = FailedJobIntakeDialog(
                service, session.principal, job, host,
                open_work=lambda reference: controller.open_work_planning(reference=reference),
                background_workers=getattr(controller, "_background_workers", None),
            )
            dialogs[job_id] = dialog
        dialog.show()
        dialog.raise_()

    def delete_job(job) -> None:
        if (
            QMessageBox.question(
                host, "Удалить задание", "Удалить задание из списка и pipeline? Выполнение будет отменено."
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            controller.delete_agent_job(job)
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось удалить задание", str(exc))
        refresh()

    def import_partial_job(job) -> None:
        if QMessageBox.question(
            host,
            "Импортировать частичный результат",
            "Импортировать доступные результаты задания?",
        ) != QMessageBox.StandardButton.Yes:
            return
        from PyQt6.QtWidgets import QProgressDialog

        from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread

        active = getattr(host, "_partial_import_workers", None)
        if active is None:
            active = host._partial_import_workers = set()
        if active:
            return
        dialog = QProgressDialog("Импорт результатов на сервере…", "", 0, 0, host)
        dialog.setWindowTitle("Импорт результатов")
        dialog.setCancelButton(None)
        worker = _BackgroundCallThread(lambda: controller.import_partial_agent_job(job, refresh_ui=False), parent=host)
        active.add(worker)

        def done(_result=None) -> None:
            dialog.close()
            controller._refresh_current_matrix()
            refresh()

        def failed(message: str) -> None:
            QMessageBox.warning(host, "Не удалось импортировать результат", message)
            done()

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        worker.finished.connect(lambda: active.discard(worker))
        worker.finished.connect(worker.deleteLater)
        worker.start()
        dialog.show()

    def launch_selected() -> None:
        row = table.currentRow()
        if row < 0 or row >= len(row_work):
            QMessageBox.information(host, "Задание не выбрано", "Выберите строку в списке работы.")
            return
        kind, work = row_work[row]
        if kind == "order" and str(work.assignee_id) not in (assigned_ids() or ()):
            QMessageBox.information(host, "Задание выдано", "Запустить задание может назначенный исполнитель.")
            return
        try:
            controller.launch_selected_work(kind, work)
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось запустить плагин", str(exc))

    def report_progress(order) -> None:
        count, accepted = QInputDialog.getInt(
            host, "Ход проверки", f"Сколько кадров проверено из {order.frame_count}:",
            order.checked_frame_count, 0, order.frame_count,
        )
        if not accepted:
            return
        try:
            service.report_work_progress(
                order, checked_frame_count=count, principal=session.principal, idempotency_key=str(uuid4()),
            )
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось сохранить ход проверки", str(exc))
            return
        refresh()

    project_cache: dict[str, object] = {}
    permissions_cache: dict[str, object] = {}
    layers_cache: dict[str, dict[str, str]] = {}
    batches_cache: dict[str, tuple] = {}
    jobs_cache: dict[str, tuple] = {}
    orders_cache: dict[str, tuple] = {}
    performer_cache: tuple = ()

    def refresh(project_ids: tuple[str, ...] | None = None) -> None:
        try:
            populate(project_ids)
        except RemoteServerError as exc:
            load_error.setText(f"Не удалось обновить список работ. Нажмите «Обновить», чтобы повторить.\n{exc}")
            load_error.show()
            launch_button.setEnabled(False)
            return
        load_error.clear()
        load_error.hide()
        launch_button.setEnabled(True)

    def assigned_ids() -> tuple[str, ...] | None:
        principal_ids = _principal_ids_for_work(service, session)
        if not principal_ids:
            return None
        return tuple(
            str(performer.id)
            for performer in performer_cache
            if str(getattr(performer, "principal_id", "") or "") in principal_ids
        )

    def load_orders(projects=None):
        if not hasattr(service, "work_orders"):
            return ()
        assignees = assigned_ids()
        creators = tuple(sorted(_principal_ids_for_work(service, session)))
        if projects == ():
            return ()
        filters = {"assignee_ids": assignees}
        if creators:
            filters["created_by_ids"] = creators
        return service.work_orders(projects=projects, **filters)

    def populate(project_ids: tuple[str, ...] | None = None) -> None:
        nonlocal performer_cache
        full_refresh = project_ids is None or not project_cache or any(pid not in project_cache for pid in project_ids)
        if full_refresh:
            project_rows = _catalog_projects(service)
            project_cache.clear()
            project_cache.update((str(project.id), project) for project in (() if project_rows is None else project_rows))
            permissions_cache.clear()
            layers_cache.clear()
            batches_cache.clear()
            jobs_cache.clear()
            orders_cache.clear()
            principal_ids = _principal_ids_for_work(service, session)
            filters = {"principal_ids": tuple(sorted(principal_ids))} if principal_ids else {}
            performer_cache = tuple(service.list_performers(include_archived=True, **filters))
            target_rows = tuple(project_cache.values())
        else:
            project_rows = tuple(project_cache.values())
            target_rows = tuple(project_cache[pid] for pid in project_ids)
        for project in target_rows:
            project_id = str(project.id)
            permissions_cache[project_id] = service.project_permissions(project_id, session.principal)
            layers_cache[project_id] = {
                str(layer.id): layer.name for layer in service.list_layers(project_id, include_archived=True)
            }
            if not full_refresh:
                selected = (project,)
                batches_cache[project_id] = tuple(_call_with_projects(service.review_batches, selected))
                jobs_cache[project_id] = tuple(_call_with_projects(service.plugin_jobs, selected))
                orders_cache[project_id] = tuple(_call_with_projects(load_orders, selected))
        if full_refresh and project_rows:
            for cache, method in (
                (batches_cache, service.review_batches),
                (jobs_cache, service.plugin_jobs),
                (orders_cache, load_orders),
            ):
                grouped = {project_id: [] for project_id in project_cache}
                if method is not None:
                    for item in _call_with_projects(method, project_rows):
                        grouped.setdefault(str(item.project_id), []).append(item)
                cache.update({project_id: tuple(items) for project_id, items in grouped.items()})
        projects = {
            str(project.id): project.name
            for project in (() if project_rows is None else project_rows)
        }
        project_permissions = permissions_cache
        layers = {
            layer_id: name
            for project_layers in layers_cache.values()
            for layer_id, name in project_layers.items()
        }
        performer_rows = performer_cache
        if not project_rows:
            batches = tuple(_call_with_projects(service.review_batches, project_rows))
            jobs = tuple(_call_with_projects(service.plugin_jobs, project_rows))
            orders = tuple(_call_with_projects(load_orders, project_rows))
        else:
            batches = tuple(item for rows in batches_cache.values() for item in rows)
            jobs = tuple(item for rows in jobs_cache.values() for item in rows)
            orders = tuple(item for rows in orders_cache.values() for item in rows)
        principal_ids = _principal_ids_for_work(service, session)
        if principal_ids:
            assigned = {
                str(performer.id)
                for performer in performer_rows
                if str(getattr(performer, "principal_id", "") or "") in principal_ids
            }
            orders = tuple(
                order for order in orders
                if str(order.assignee_id) in assigned or str(order.created_by) in principal_ids
            )
        performers = {str(performer.id): performer.name for performer in performer_rows}
        missing = {str(item.assignee_id) for item in (*batches, *orders)}.difference(performers)
        if missing:
            named = tuple(service.list_performers(include_archived=True, performer_ids=tuple(sorted(missing))))
            performer_cache = (*performer_cache, *named)
            performers.update((str(performer.id), performer.name) for performer in named)
        file_jobs = _file_work_job_ids(orders)
        linked_jobs = {str(job.id): job for job in jobs}
        linked_batches = {str(batch.id): batch for batch in batches}
        jobs = tuple(job for job in jobs if str(job.id) not in file_jobs)
        work_states = {
            "issued": "Выдано",
            "running": "Выполняется",
            "completed": "Завершено",
            "cancelled": "Отменено",
        }
        # Releasing previous cell widgets: the table keeps cell widgets as children,
        # so rebuilding rows (e.g. the periodic progress refresh) without removing them
        # leaks the old progress bars and action hosts. Detach them before resizing.
        for _row in range(table.rowCount()):
            for _column in range(table.columnCount()):
                _stale = table.cellWidget(_row, _column)
                if _stale is not None:
                    table.removeCellWidget(_row, _column)
                    _stale.setParent(None)
        table.setRowCount(len(batches) + len(jobs) + len(orders))
        row_work.clear()
        row_work.extend(("review", batch) for batch in batches)
        row_work.extend(("job", job) for job in jobs)
        row_work.extend(("order", order) for order in orders)
        for row, batch in enumerate(batches):
            values = (
                "Проверка",
                projects.get(str(batch.project_id), str(batch.project_id)),
                layers.get(str(batch.layer_id), str(batch.layer_id)),
                performers.get(str(batch.assignee_id), str(batch.assignee_id)),
                review_states.get(batch.state.value, batch.state.value),
                "" if batch.due_at is None else batch.due_at.astimezone().strftime("%d.%m.%Y %H:%M"),
                str(len(batch.items)),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(bounded_popup_text(value))
                table.setItem(row, column, item)
            action_host = QWidget(table)
            action_layout = QHBoxLayout(action_host)
            action_layout.setContentsMargins(0, 0, 0, 0)
            permissions = project_permissions.get(str(batch.project_id), frozenset())
            if Permission.ASSIGN_WORK in permissions:
                repeat = QPushButton("Повторно выгрузить", action_host)
                repeat.setEnabled(
                    batch.state.value not in {"completed", "cancelled"}
                )
                repeat.clicked.connect(
                    lambda _checked=False, value=batch: repeat_export(value)
                )
                action_layout.addWidget(repeat)
            if (
                batch.state.value == "awaiting_acceptance"
                and Permission.ACCEPT_REVIEW in permissions
            ):
                accept_button = QPushButton("Принять", action_host)
                accept_button.clicked.connect(
                    lambda _checked=False, value=batch: accept(value)
                )
                action_layout.addWidget(accept_button)
                changes_button = QPushButton("На доработку", action_host)
                changes_button.clicked.connect(
                    lambda _checked=False, value=batch: request_changes(value)
                )
                action_layout.addWidget(changes_button)
            if (
                batch.state.value not in {"completed", "cancelled"}
                and Permission.MANAGE_REVIEW in permissions
            ):
                cancel_button = QPushButton("Отменить", action_host)
                cancel_button.clicked.connect(
                    lambda _checked=False, value=batch: cancel(value)
                )
                action_layout.addWidget(cancel_button)
            table.setCellWidget(row, 7, action_host)
        for offset, job in enumerate(jobs, start=len(batches)):
            values = (
                "Плагин",
                projects.get(str(job.project_id), str(job.project_id)),
                layers.get(str(job.layer_id), str(job.layer_id)),
                "—",
                job_states.get(job.state.value, job.state.value),
                job.updated_at.astimezone().strftime("%d.%m.%Y %H:%M"),
                f"{job.progress * 100:.0f} %",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(bounded_popup_text(value))
                table.setItem(offset, column, item)
            progress = QProgressBar(table)
            progress.setRange(0, 100)
            progress.setValue(max(0, min(100, round(job.progress * 100))))
            progress.setFormat("%p%")
            table.setCellWidget(offset, 6, progress)
            action_host = QWidget(table)
            action_layout = QHBoxLayout(action_host)
            action_layout.setContentsMargins(0, 0, 0, 0)
            permissions = project_permissions.get(str(job.project_id), frozenset())
            if job.state.value in {"failed", "recovery_required"} and Permission.ASSIGN_WORK in permissions:
                intake_button = QPushButton("Создать задачу по сбою…", action_host)
                intake_button.clicked.connect(lambda _checked=False, value=job: create_failed_job_task(value))
                action_layout.addWidget(intake_button)
            if (
                job.state.value == "recovery_required"
                and Permission.RUN_PLUGIN in permissions
            ):
                retry = QPushButton("Повторить", action_host)
                retry.clicked.connect(
                    lambda _checked=False, value=job: retry_job(value)
                )
                action_layout.addWidget(retry)
            if (
                job.state.value == "partial"
                and Permission.RUN_PLUGIN in permissions
            ):
                partial = QPushButton("Импортировать", action_host)
                partial.clicked.connect(
                    lambda _checked=False, value=job: import_partial_job(value)
                )
                action_layout.addWidget(partial)
            if (
                job.state.value not in {"succeeded", "failed", "cancelled"}
                and Permission.RUN_PLUGIN in permissions
            ):
                cancel_button = QPushButton("Отменить", action_host)
                cancel_button.clicked.connect(
                    lambda _checked=False, value=job: cancel_job(value)
                )
                action_layout.addWidget(cancel_button)
            if job.error:
                action_host.setToolTip(bounded_popup_text(job.error))
            if Permission.RUN_PLUGIN in permissions:
                delete_button = QPushButton("Удалить", action_host)
                delete_button.clicked.connect(lambda _checked=False, value=job: delete_job(value))
                action_layout.addWidget(delete_button)
            table.setCellWidget(offset, 7, action_host)
        for offset, order in enumerate(orders, start=len(batches) + len(jobs)):
            batch = linked_batches.get(str(order.related_batch_id))
            job = linked_jobs.get(str(order.related_job_id))
            state = work_states.get(order.state.value, order.state.value)
            progress_text = f"Кадров: {order.frame_count}"
            if order.state.value == "completed":
                progress_text += " · завершено"
            elif order.state.value == "cancelled":
                progress_text += " · отменено"
            elif batch is not None:
                state = review_states.get(batch.state.value, batch.state.value)
                progress_text += " · " + {
                    "issued": "результат ещё не возвращён",
                    "partially_returned": "результат возвращён частично",
                    "awaiting_acceptance": "результат возвращён, ожидает принятия",
                    "changes_requested": "ожидается доработка",
                    "completed": "принято",
                    "cancelled": "отменено",
                }.get(batch.state.value, "ход выполнения неизвестен")
            elif order.transport == "files" and order.placement.value == "external":
                progress_text += " · ход выполнения неизвестен до возврата"
            elif job is not None:
                state = job_states.get(job.state.value, job.state.value)
                progress_text += f" · {job.progress * 100:.0f} %"
            else:
                progress_text += " · ход выполнения неизвестен"
            if order.kind.value == "vector_review":
                if batch is not None and batch.state.value == "completed":
                    progress_text = f"Принято {order.frame_count} из {order.frame_count} · результат проверки"
                elif order.state.value == "completed":
                    progress_text = "Проверка завершена"
                else:
                    progress_text = f"Проверено {order.checked_frame_count} из {order.frame_count} · по отчёту исполнителя"
            values = (
                order.kind.title,
                projects.get(str(order.project_id), str(order.project_id)),
                layers.get(str(order.layer_id), str(order.layer_id)),
                performers.get(str(order.assignee_id), str(order.assignee_id)),
                state,
                "" if order.due_at is None else order.due_at.astimezone().strftime("%d.%m.%Y %H:%M"),
                progress_text,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(bounded_popup_text(value))
                table.setItem(offset, column, item)
            action_host = QWidget(table)
            action_layout = QHBoxLayout(action_host)
            action_layout.setContentsMargins(0, 0, 0, 0)
            if order.state.value in {"issued", "running"}:
                can_execute = str(order.assignee_id) in (assigned_ids() or ())
                if order.kind.value == "vector_review" and can_execute:
                    progress_button = QPushButton("Указать прогресс", action_host)
                    progress_button.clicked.connect(lambda _checked=False, value=order: report_progress(value))
                    action_layout.addWidget(progress_button)
                if can_execute:
                    open_button = QPushButton("Открыть", action_host)
                    open_button.clicked.connect(lambda _checked=False, value=order: controller.open_issued_work(value))
                    action_layout.addWidget(open_button)
                if can_execute and order.launch_mode == "review-package" and order.placement.value == "server":
                    return_button = QPushButton("Вернуть", action_host)
                    return_button.clicked.connect(lambda _checked=False, value=order: controller.return_issued_work(value))
                    action_layout.addWidget(return_button)
                if order.kind.value != "vector_review" and order.transport != "http":
                    finish_button = QPushButton("Завершить", action_host)
                    finish_button.clicked.connect(
                        lambda _checked=False, value=order: controller.complete_issued_work(value)
                    )
                    action_layout.addWidget(finish_button)
                permissions = project_permissions.get(str(order.project_id), frozenset())
                cancel_permission = Permission.MANAGE_REVIEW if order.related_batch_id else Permission.ASSIGN_WORK
                if str(order.created_by) in principal_ids or cancel_permission in permissions:
                    cancel_button = QPushButton("Отменить", action_host)
                    cancel_button.clicked.connect(lambda _checked=False, value=order: controller.cancel_issued_work(value))
                    action_layout.addWidget(cancel_button)
            table.setCellWidget(offset, 7, action_host)
        filter_issued()
        _fit_my_work_table(table)

    refresh_button.clicked.connect(lambda: refresh())
    launch_button.clicked.connect(launch_selected)
    progress_timer = QTimer(host)
    progress_timer.setInterval(10000)

    def refresh_active_progress() -> None:
        if not host.isVisible() or getattr(host, "_progress_worker", None) is not None:
            return
        active_projects = tuple(
            project_cache[project_id]
            for project_id, rows in jobs_cache.items()
            if project_id in project_cache
            and getattr(service, "is_remote_project", lambda _project_id: False)(project_id)
            and any(
                job.state.value in {"queued", "staging", "running", "waiting_for_user", "importing"}
                for job in rows
            )
        )
        if not active_projects:
            return
        from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread

        worker = _BackgroundCallThread(
            lambda: tuple(_call_with_projects(service.plugin_jobs, active_projects)), parent=host,
        )
        host._progress_worker = worker

        def apply_progress(jobs) -> None:
            grouped = {str(project.id): [] for project in active_projects}
            for job in jobs:
                grouped.setdefault(str(job.project_id), []).append(job)
            jobs_cache.update({project_id: tuple(items) for project_id, items in grouped.items()})
            populate(())
            load_error.clear()
            load_error.hide()

        worker.succeeded.connect(apply_progress)
        def failed_progress(message: str) -> None:
            load_error.setText(f"Не удалось обновить ход задания: {message}")
            load_error.show()

        worker.failed.connect(failed_progress)
        worker.finished.connect(lambda: setattr(host, "_progress_worker", None))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    progress_timer.timeout.connect(refresh_active_progress)
    progress_timer.start()
    host._progress_timer = progress_timer
    controller.my_work_refresh = _refresh_while_visible(host, refresh)
    return host

def _fit_my_work_table(table) -> None:
    """Size columns to their headers and keep action buttons inside the row."""
    from PyQt6.QtWidgets import QPushButton, QSizePolicy

    header = table.horizontalHeader()
    actions = table.columnCount() - 1
    for column in range(max(0, actions)):
        header_width = header.sectionSizeHint(column)
        content = table.sizeHintForColumn(column)
        table.setColumnWidth(column, max(header_width, min(content, 240)))
    width = header.sectionSizeHint(actions) if actions >= 0 else 0
    for row in range(table.rowCount()):
        widget = table.cellWidget(row, actions)
        if widget is None:
            if table.rowHeight(row) > TABLE_ROW_HEIGHT_LIMIT:
                table.setRowHeight(row, TABLE_ROW_HEIGHT_LIMIT)
            continue
        for button in widget.findChildren(QPushButton):
            button.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            button.setMinimumWidth(button.sizeHint().width())
        widget.adjustSize()
        width = max(width, widget.sizeHint().width() + 8)
        height = min(max(widget.sizeHint().height() + 4, 36), TABLE_ROW_HEIGHT_LIMIT)
        table.setRowHeight(row, height)
    if actions >= 0:
        table.setColumnWidth(actions, max(width, 72))


if TYPE_CHECKING:
    from kraken_hub.presentation.qt.manager_app import DesktopController
