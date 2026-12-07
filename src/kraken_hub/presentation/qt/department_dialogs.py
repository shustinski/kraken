"""Forms for creating department work and applying a task command."""

from datetime import UTC, datetime

from PyQt6.QtCore import QDateTime
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QTextEdit,
)

from kraken_hub.presentation.qt.work_kind_labels import work_kind_selector
from kraken_manager.application.department_work import TASK_REASON_REQUIRED

TASK_ACTIONS = {
    "schedule": "Назначение и сроки",
    "start": "Взять в работу",
    "block": "Заблокировать",
    "submit": "Сдать результат",
    "accept": "Принять",
    "return": "Вернуть на доработку",
    "reopen": "Открыть повторно",
    "archive": "Отправить в архив",
    "restore": "Восстановить из архива",
    "cancel": "Отменить задачу",
    "link": "Привязать задание Kraken",
    "comment": "Добавить комментарий",
    "log_time": "Учесть время",
}


_JOB_NAMES = {
    "frames.binary-segment.v1": "Сегментация NeuralImage",
    "frames.binary-segment.v2": "Сегментация NeuralImage",
    "frames.vectorize.v1": "Векторизация",
    "frames.stitch.v1": "Сшивка",
}

PRIORITIES = ("Обычный", "Высокий", "Срочный")


def _priority_editor(priority=0):
    editor = QComboBox()
    for value, label in enumerate(PRIORITIES):
        editor.addItem(label, value)
    if priority >= len(PRIORITIES):
        editor.addItem(str(priority), priority)
    editor.setCurrentIndex(editor.findData(priority))
    return editor


def _editor_time(edit: QDateTimeEdit) -> str:
    return datetime.fromtimestamp(edit.dateTime().toMSecsSinceEpoch() / 1000, UTC).isoformat()


def dialog_buttons(dialog, form, label):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText(label)
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    return buttons


class NewDepartmentTaskDialog(QDialog):
    def __init__(self, panel, report):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("Добавить задачу")
        form = QFormLayout(self)
        self.title = QLineEdit()
        self.title.setObjectName("departmentTaskTitle")
        self.title.setMaxLength(255)
        form.addRow("Название", self.title)
        self.kind = work_kind_selector(lambda ru, _en: ru)
        form.addRow("Тип задачи", self.kind)
        self.priority = _priority_editor()
        form.addRow("Приоритет", self.priority)
        self.person = QComboBox()
        self.person.addItem("Без назначения", None)
        for employee in report["members"]:
            self.person.addItem(employee["name"], employee["id"])
        if len(report["members"]) == 1:
            self.person.setCurrentIndex(1)
        form.addRow("Исполнитель", self.person)
        self.project = QComboBox()
        self.project.addItem("Задача отдела без проекта", None)
        for project in report["projects"]:
            self.project.addItem(project["name"], project["id"])
        self.plan = QComboBox()
        form.addRow("Проект", self.project)
        form.addRow("План проекта", self.plan)
        self.plan.setEnabled(False)
        self.times = {}
        for key, label in (
            ("planned_start", "Плановое начало"),
            ("planned_finish", "Плановый срок"),
            ("response_due_at", "Назначить до"),
            ("completed_at", "Выполнено"),
        ):
            enabled = QCheckBox(label)
            edit = QDateTimeEdit(QDateTime.currentDateTime())
            edit.setDisplayFormat("dd.MM.yyyy HH:mm")
            edit.setCalendarPopup(True)
            edit.setEnabled(False)
            enabled.toggled.connect(edit.setEnabled)
            self.times[key] = (enabled, edit)
            form.addRow(enabled, edit)
        self.hours = QDoubleSpinBox()
        self.hours.setRange(0, 1_000_000)
        self.hours.setSuffix(" ч")
        self.hours.setEnabled(False)
        self.times["completed_at"][0].toggled.connect(self.hours.setEnabled)
        form.addRow("Учтено часов", self.hours)
        self.estimate = QDoubleSpinBox()
        self.estimate.setRange(0, 1_000_000)
        self.estimate.setSpecialValueText("Без оценки")
        self.estimate.setSuffix(" ч")
        form.addRow("Оценка работы", self.estimate)
        self.review = QCheckBox("Требуется приёмка руководителем")
        self.review.setChecked(True)
        form.addRow(self.review)
        self.note = QTextEdit()
        self.note.setMaximumHeight(86)
        form.addRow("Описание", self.note)
        self.message = QLabel()
        self.message.setWordWrap(True)
        form.addRow(self.message)
        self.buttons = dialog_buttons(self, form, "Добавить")
        self.title.textChanged.connect(self._validate)
        self.note.textChanged.connect(self._validate)
        self.project.currentIndexChanged.connect(self._load_plans)
        self.person.currentIndexChanged.connect(self._validate)
        self.times["completed_at"][0].toggled.connect(self._validate)
        self.plan.currentIndexChanged.connect(self._validate)
        self._validate()

    def _validate(self):
        valid_project = self.project.currentData() is None or self.plan.currentData() is not None
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            bool(
                self.title.text().strip()
                and valid_project
                and len(self.note.toPlainText()) <= 4000
                and (not self.times["completed_at"][0].isChecked() or self.person.currentData())
            )
        )

    def _load_plans(self):
        identifier = self.project.currentData()
        self.review.setEnabled(identifier is None)
        if identifier is not None:
            self.review.setChecked(True)
        self.plan.clear()
        self.plan.setEnabled(False)
        self.message.clear()
        self._validate()
        if identifier is None:
            return
        self.project.setEnabled(False)
        self.message.setText("Загрузка планов проекта…")

        def loaded(plans):
            if not self.isVisible():
                return
            for plan in plans:
                if plan.state.value in {"draft", "active"}:
                    self.plan.addItem(plan.title, plan.id)
            self.plan.setEnabled(bool(self.plan.count()))
            self.project.setEnabled(True)
            self.message.setText("" if self.plan.count() else "В проекте пока нет открытых планов.")
            self._validate()

        def failed(error):
            self.project.setEnabled(True)
            self.message.setText(f"Не удалось загрузить планы: {error}")

        self.panel._run(lambda: self.panel.server.list_work_plans(identifier), loaded, failed)

    def payload(self):
        payload = {
            "title": self.title.text(),
            "priority": self.priority.currentData(),
            "performer_id": self.person.currentData(),
            "kind": self.kind.currentData(),
            "description": self.note.toPlainText(),
            "project_id": self.project.currentData(),
            "plan_id": self.plan.currentData(),
            "estimated_hours": self.estimate.value(),
            "review_required": self.review.isChecked(),
        }
        for key, (enabled, date) in self.times.items():
            if enabled.isChecked():
                payload[key] = _editor_time(date)
        if "completed_at" in payload and self.hours.value():
            payload["hours"] = self.hours.value()
        return payload


class DepartmentTaskActionDialog(QDialog):
    def __init__(self, parent, task, operation, members, choices=None, *, can_mention=False):
        super().__init__(parent)
        self.setWindowTitle(TASK_ACTIONS[operation])
        self.task, self.operation = task, operation
        form = QFormLayout(self)
        form.addRow(QLabel(task["title"]))
        self.times = {}
        if operation == "schedule":
            self.priority = _priority_editor(task.get("priority", 0))
            form.addRow("Приоритет", self.priority)
            self.person = QComboBox()
            if task["workflow_state"] == "planned":
                self.person.addItem("Без назначения", None)
            for person in members:
                self.person.addItem(person["name"], person["id"])
            index = self.person.findData(task["current_performer_id"])
            if index >= 0:
                self.person.setCurrentIndex(index)
            form.addRow("Исполнитель", self.person)
            for key, label, task_field in (
                ("planned_start", "Начало", "schedule_start"),
                ("planned_finish", "Срок", "schedule_finish"),
                ("response_due_at", "Назначить до", "response_due_at"),
            ):
                enabled = QCheckBox(label)
                edit = QDateTimeEdit(QDateTime.currentDateTime())
                edit.setCalendarPopup(True)
                edit.setDisplayFormat("dd.MM.yyyy HH:mm")
                value = task.get(task_field)
                if value:
                    edit.setDateTime(
                        QDateTime.fromMSecsSinceEpoch(int(datetime.fromisoformat(value).timestamp() * 1000))
                    )
                enabled.setChecked(bool(value))
                edit.setEnabled(enabled.isChecked())
                enabled.toggled.connect(edit.setEnabled)
                self.times[key] = (enabled, edit)
                form.addRow(enabled, edit)
            self.hours = QDoubleSpinBox()
            self.hours.setRange(0, 1_000_000)
            self.hours.setValue(task["estimated_hours"])
            self.hours.setSpecialValueText("Без оценки")
            form.addRow("Оценка, ч", self.hours)
        if operation == "submit":
            self.hours = QDoubleSpinBox()
            self.hours.setRange(task["actual_hours"], max(1_000_000, task["actual_hours"]))
            self.hours.setValue(task["actual_hours"])
            form.addRow("Всего учтено, ч", self.hours)
        if operation == "log_time":
            self.hours = QDoubleSpinBox()
            self.hours.setRange(0.01, 1_000_000)
            form.addRow("Добавить часов", self.hours)
        if operation == "link":
            self.reference = QComboBox()
            for key, kind, entries in (
                ("work_order_id", "Задание", choices["orders"]),
                ("plugin_job_id", "Вычисление", choices["jobs"]),
            ):
                for entry in entries:
                    if entry.get("assignee_id") and task["current_performer_id"] not in {None, entry["assignee_id"]}:
                        continue
                    label = _JOB_NAMES.get(entry.get("capability"), kind)
                    self.reference.addItem(f"{label} · {entry['label']}", (key, entry["id"]))
            form.addRow("Связать с", self.reference)
        self.comment = QLineEdit()
        self.comment.setMaxLength(4000)
        requires_reason = operation in TASK_REASON_REQUIRED or operation in task.get("actions_requiring_reason", ())
        form.addRow("Причина" if requires_reason else "Комментарий", self.comment)
        self.mention = None
        if operation == "comment" and can_mention and task["current_performer_id"]:
            self.mention = QCheckBox("Упомянуть исполнителя")
            form.addRow(self.mention)
        buttons = dialog_buttons(self, form, TASK_ACTIONS[operation])
        if requires_reason or operation == "comment":
            ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
            ok.setEnabled(False)
            self.comment.textChanged.connect(lambda value: ok.setEnabled(bool(value.strip())))
        if operation == "link":
            buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.reference.count() > 0)

    def payload(self):
        data = {field: self.task[field] for field in ("item_id", "project_id", "plan_id", "revision")}
        data.update(operation=self.operation, comment=self.comment.text())
        if self.mention is not None and self.mention.isChecked():
            data["mention_assignee"] = True
        if self.operation == "schedule":
            data.update(
                performer_id=self.person.currentData(),
                estimated_hours=self.hours.value(),
                priority=self.priority.currentData(),
            )
            data.update(
                {
                    key: _editor_time(date) if enabled.isChecked() else None
                    for key, (enabled, date) in self.times.items()
                }
            )
        if self.operation in {"submit", "log_time"}:
            data["hours"] = self.hours.value()
        if self.operation == "link":
            kind, identifier = self.reference.currentData()
            data[kind] = identifier
        return data
