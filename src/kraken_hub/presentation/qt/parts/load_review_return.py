"""manager_app: load review return."""
from __future__ import annotations
from uuid import uuid4


class LoadReviewReturnMixin:
    def _run_review_return_step(self, label, function, on_success) -> None:
        from PyQt6.QtWidgets import QMessageBox, QProgressDialog

        from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread

        if getattr(self, "_review_return_worker", None) is not None:
            return
        dialog = QProgressDialog(label, "", 0, 0, self.shell)
        dialog.setWindowTitle("Возврат проверки")
        dialog.setCancelButton(None)
        worker = _BackgroundCallThread(function, parent=self.shell)
        self._review_return_worker = worker
        workers = self.__dict__.setdefault("_background_workers", set())
        workers.add(worker)

        def finished() -> None:
            workers.discard(worker)
            if self._review_return_worker is worker:
                self._review_return_worker = None

        def succeeded(result) -> None:
            self._review_return_worker = None
            dialog.close()
            on_success(result)

        def failed(message: str) -> None:
            dialog.close()
            QMessageBox.warning(self.shell, "Не удалось вернуть проверку", message)

        worker.succeeded.connect(succeeded)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        dialog.show()
        worker.start()

    def load_review_return(self, source: str | None = None, *, discard_after_commit: bool = False) -> None:
        from PyQt6.QtWidgets import QFileDialog

        if source is None:
            source = QFileDialog.getExistingDirectory(
                self.shell, "Выберите папку с проверенными файлами", "", QFileDialog.Option.DontUseNativeDialog,
            )
        if source:
            self._run_review_return_step(
                "Проверка возвращаемых файлов…",
                lambda: self.service.review_return_preflight(
                    principal=self.session.principal, source=source, idempotency_key=str(uuid4()),
                ),
                lambda result: self._preview_review_return(source, *result, discard_after_commit=discard_after_commit),
            )

    def _preview_review_return(self, source, batch, plan, *, discard_after_commit: bool) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import (
            QDialog,
            QDialogButtonBox,
            QHeaderView,
            QLabel,
            QTableWidget,
            QTableWidgetItem,
            QVBoxLayout,
        )

        labels = {
            "changed": "Изменён",
            "unchanged": "Без изменений",
            "missing": "Отсутствует",
            "extra": "Лишний",
            "duplicate": "Дубликат",
            "invalid": "Повреждён",
            "stale_base_conflict": "Конфликт исходной версии",
        }
        preview = QDialog(self.shell)
        preview.setWindowTitle("Предварительная проверка")
        preview.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        preview.setMinimumSize(560, 320)
        preview.resize(760, 500)
        preview_layout = QVBoxLayout(preview)
        counts: dict[str, int] = {}
        for item in plan.report.items:
            key = item.status.value
            counts[key] = counts.get(key, 0) + 1
        summary = QLabel(
            "\n".join(f"{labels.get(key, key)}: {value}" for key, value in counts.items())
            or "Файлы не найдены.",
            preview,
        )
        preview_layout.addWidget(summary)
        details = QTableWidget(len(plan.report.items), 2, preview)
        details.setHorizontalHeaderLabels(("Файл", "Результат"))
        for row, item in enumerate(plan.report.items):
            details.setItem(row, 0, QTableWidgetItem(item.relative_path))
            details.setItem(
                row,
                1,
                QTableWidgetItem(labels.get(item.status.value, item.status.value)),
            )
        details.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        details.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        preview_layout.addWidget(details, 1)
        buttons = QDialogButtonBox(preview)
        import_button = buttons.addButton(
            "Подтвердить возврат проверенных файлов",
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        buttons.addButton("Отмена", QDialogButtonBox.ButtonRole.RejectRole)
        import_button.setEnabled(plan.report.can_commit)
        buttons.accepted.connect(preview.accept)
        buttons.rejected.connect(preview.reject)
        preview_layout.addWidget(buttons)
        if preview.exec() != QDialog.DialogCode.Accepted:
            return
        def commit():
            result = self.service.commit_review_return(
                principal=self.session.principal,
                batch=batch,
                source=source,
                idempotency_key=str(uuid4()),
            )
            if discard_after_commit and result.batch.state.value in {"completed", "awaiting_acceptance"}:
                import logging
                import shutil

                try:
                    shutil.rmtree(source)
                except OSError:
                    logging.getLogger(__name__).warning("Could not remove submitted review cache", exc_info=True)
            return result

        self._run_review_return_step("Возврат файлов на сервер…", commit, self._review_return_committed)

    def _review_return_committed(self, result) -> None:
        from PyQt6.QtWidgets import QMessageBox
        from kraken_manager.domain.identity import Permission

        if result.batch.state.value != "awaiting_acceptance":
            QMessageBox.information(
                self.shell,
                "Проверка загружена",
                "Возврат сохранён. Оставшиеся кадры ещё ожидаются.",
            )
            self._refresh_current_matrix()
            return
        permissions = self.service.project_permissions(result.batch.project_id, self.session.principal)
        if Permission.ACCEPT_REVIEW not in permissions:
            QMessageBox.information(self.shell, "Проверка загружена", "Возврат сохранён и ожидает принятия руководителем.")
            self._refresh_current_matrix()
            return
        decision = QMessageBox(self.shell)
        decision.setWindowTitle("Проверенные файлы загружены")
        decision.setText(
            f"Загружено изменённых файлов: {len(result.candidate_versions)}.\n"
            "Принять результат проверки, включая кадры без изменений, или вернуть на доработку?"
        )
        accept_button = decision.addButton("Принять", QMessageBox.ButtonRole.AcceptRole)
        changes_button = decision.addButton("На доработку", QMessageBox.ButtonRole.DestructiveRole)
        decision.addButton("Позже", QMessageBox.ButtonRole.RejectRole)
        decision.exec()
        try:
            if decision.clickedButton() is accept_button:
                answer = QMessageBox.question(
                    self.shell,
                    "Подтверждение",
                    "Использовать загруженные файлы как текущие?",
                )
                if answer == QMessageBox.StandardButton.Yes:
                    self.service.accept_review(
                        principal=self.session.principal,
                        batch=result.batch,
                        candidate_version_ids=self.service.review_candidate_version_ids(result.batch),
                        idempotency_key=str(uuid4()),
                    )
            elif decision.clickedButton() is changes_button:
                self._request_review_changes(result.batch)
        except Exception as exc:
            QMessageBox.warning(self.shell, "Не удалось изменить состояние проверки", str(exc))
        self._refresh_current_matrix()
