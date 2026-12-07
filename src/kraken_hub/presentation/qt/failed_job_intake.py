"""Create a manager-reviewed defect from one failed computation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from kraken_hub.application.remote_error import RemoteServerError
from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread
from kraken_manager.domain.identity import Permission, Principal
from kraken_manager.domain.planning import PlanRevisionConflict, WorkPlan, WorkPlanState
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.domain.workflows import PluginJob

if TYPE_CHECKING:
    from kraken_hub.application.workspace import ProjectWorkspaceService

T = TypeVar("T")


class FailedJobIntakeDialog(QDialog):
    def __init__(
        self,
        service: ProjectWorkspaceService,
        principal: Principal,
        job: PluginJob,
        parent: QWidget | None = None,
        *,
        open_work: Callable[[WorkReference], None],
        background_workers: set[_BackgroundCallThread] | None = None,
    ) -> None:
        super().__init__(parent)
        self.service, self.principal, self.job = service, principal, job
        self._open_work = open_work
        self._background_workers = background_workers
        self._worker: _BackgroundCallThread | None = None
        self._pending: tuple[str, str, int, str] | None = None
        self._saved = False
        self._reference: WorkReference | None = None
        self.setWindowTitle("Задача по сбою вычисления")
        self.resize(560, 250)
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Создайте задачу типа «Дефект» для разбора выбранного сбоя. "
            "Область работы и связь с вычислением будут сохранены автоматически.\n"
            f"Вычисление: {job.id}",
        )
        hint.setTextFormat(Qt.TextFormat.PlainText)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self.plans = QComboBox()
        self.plans.setObjectName("failedJobPlans")
        self.title = QLineEdit("Разобрать сбой вычисления")
        self.title.setMaxLength(500)
        form.addRow("План", self.plans)
        form.addRow("Название задачи", self.title)
        layout.addLayout(form)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.create_button = QPushButton("Создать задачу")
        self.open_button = QPushButton("Открыть задачу")
        self.reload_button = QPushButton("Обновить планы")
        self.buttons.addButton(self.reload_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.create_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.open_button, QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(self.buttons)
        self.buttons.rejected.connect(self.reject)
        self.create_button.clicked.connect(self._create)
        self.open_button.clicked.connect(self._open_created)
        self.reload_button.clicked.connect(self._load)
        self.title.textChanged.connect(self._update_controls)
        self.plans.currentIndexChanged.connect(self._update_controls)
        self._load()

    def _check_permission(self) -> None:
        if self.job.state.value not in {"failed", "recovery_required"}:
            raise ValueError("Создание задачи доступно только для сбоя вычисления")
        permissions = self.service.project_permissions(str(self.job.project_id), self.principal)
        if Permission.ASSIGN_WORK not in permissions:
            raise PermissionError("Нет права назначать работы в этом проекте")

    def _load(self) -> None:
        def load() -> tuple[WorkPlan, ...]:
            self._check_permission()
            return tuple(self.service.list_work_plans(str(self.job.project_id)))

        def loaded(plans: tuple[WorkPlan, ...]) -> None:
            selected = self.plans.currentData()
            self.plans.clear()
            for plan in plans:
                if plan.state not in {WorkPlanState.COMPLETED, WorkPlanState.CANCELLED}:
                    self.plans.addItem(plan.title, plan)
                    if selected is not None and selected.id == plan.id:
                        self.plans.setCurrentIndex(self.plans.count() - 1)
            self.status.setText(
                "Выберите план и подтвердите создание задачи."
                if self.plans.count()
                else "Нет доступных планов. Создайте план в разделе планирования работ."
            )

        self._run(load, loaded)

    def _update_controls(self) -> None:
        idle = self._worker is None
        editable = idle and not self._saved
        plan = self.plans.currentData()
        if editable and self._pending is None:
            linked = self._linked_task(plan)
            self._reference = WorkReference(str(self.job.project_id), plan.id, linked.id) if linked else None
        self.plans.setEnabled(editable)
        self.title.setEnabled(editable)
        self.reload_button.setEnabled(editable)
        self.create_button.setEnabled(
            editable and plan is not None and self._reference is None and bool(self.title.text().strip())
        )
        self.open_button.setEnabled(idle and self._reference is not None)
        self.buttons.button(QDialogButtonBox.StandardButton.Close).setEnabled(idle)

    def _linked_task(self, plan: WorkPlan | None):
        return next((item for item in plan.items if str(self.job.id) in item.plugin_job_ids), None) if plan else None

    def _create(self) -> None:
        plan: WorkPlan | None = self.plans.currentData()
        title = self.title.text().strip()
        if self._worker is not None or self._saved or self._reference is not None or plan is None or not title:
            return
        if self._pending is None or self._pending[:2] != (plan.id, title):
            self._pending = (plan.id, title, plan.revision, str(uuid4()))
        plan_id, title, revision, key = self._pending

        def create() -> WorkPlan:
            self._check_permission()
            return self.service.mutate_work_plan(
                project_id=str(self.job.project_id),
                plan_id=plan_id,
                operation="add_failed_job",
                arguments={"job_id": str(self.job.id), "title": title},
                expected_revision=revision,
                principal=self.principal,
                idempotency_key=key,
            )

        def saved(changed: WorkPlan) -> None:
            self._saved = True
            item = self._linked_task(changed)
            if item is None:
                self.status.setText("Задача сохранена, но её ссылка не определена. Откройте выбранный план.")
                return
            self._reference = WorkReference(str(self.job.project_id), changed.id, item.id)
            self.status.setText(f"Задача создана: {self._reference.short_label}")

        def rejected(error: Exception) -> None:
            if isinstance(error, PlanRevisionConflict) or (
                isinstance(error, RemoteServerError) and error.status == 409
            ):
                self._pending = None
                self.status.setText("План изменился. Обновите планы и повторите создание задачи.")

        self._run(create, saved, rejected)

    def _open_created(self) -> None:
        if self._reference is not None:
            self._open_work(self._reference)

    def _run(
        self,
        call: Callable[[], T],
        callback: Callable[[T], None],
        on_failure: Callable[[Exception], None] | None = None,
    ) -> None:
        if self._worker is not None:
            return
        failure: Exception | None = None

        def execute() -> T:
            nonlocal failure
            try:
                return call()
            except Exception as exc:
                # Preserve the exception type across the existing worker's text-only error signal.
                failure = exc
                raise

        worker = _BackgroundCallThread(execute, parent=self)
        self._worker = worker
        if self._background_workers is not None:
            self._background_workers.add(worker)
        self.status.setText("Выполнение…")
        self._update_controls()

        def finished() -> None:
            if self._background_workers is not None:
                self._background_workers.discard(worker)
            self._worker = None
            self._update_controls()

        def failed(message: str) -> None:
            self.status.setText(f"Не удалось выполнить действие: {message}")
            if on_failure is not None and failure is not None:
                on_failure(failure)

        worker.succeeded.connect(callback)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def reject(self) -> None:
        if self._worker is None:
            super().reject()

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)
