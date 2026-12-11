"""manager_app: issue performer work and open it in the matching program."""

from __future__ import annotations

from hashlib import sha256
from contextvars import copy_context
from functools import partial
from pathlib import Path
from uuid import uuid4

from PyQt6.QtCore import Qt

from kraken_manager.domain.project import RepresentationKind, primary_cif
from kraken_manager.domain.work_orders import WorkOrder
from kraken_manager.domain.work_reference import WorkReference


def _issued_work_message(order) -> str:
    summary = f"{order.kind.title}\nКадров: {order.frame_count}"
    if order.placement.value == "server" or order.transport == "http":
        return summary + "\nПапка на сервере создана автоматически. Доступ к работе — по HTTP."
    message = summary + f"\nПапка: {order.destination}"
    if order.kind.value == "vectorize":
        message += "\nПосле сохранения результата автор выдачи принимает его кнопкой «Завершить»."
    return message


_KIND_CHOICES = (
    ("Проверка и исправление CIF", "vector_review"),
    ("Векторизация", "vectorize"),
    ("Обучение модели", "train"),
    ("Сшивка", "stitch"),
)
_PLACEMENT_CHOICES = (
    ("Внешний накопитель", "external"),
    ("На сервере", "server"),
)


def _run_issue_io(
    controller, label, operation, *, title="Выдача работы", report_progress=False,
    modality=Qt.WindowModality.ApplicationModal,
):
    """Keep the modal caller and its card alive while package I/O runs."""
    from threading import Event

    from PyQt6.QtCore import QEventLoop
    from PyQt6.QtWidgets import QProgressDialog
    from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread, _LayerCreateThread

    progress = QProgressDialog(label, "", 0, 0, controller.shell)
    progress.setWindowTitle(title)
    progress.setWindowModality(modality)
    progress.setCancelButton(None)
    progress.setMinimumDuration(0)
    loop = QEventLoop()
    context = copy_context()
    if report_progress:
        def perform(*, progress, cancelled):
            return context.run(operation, progress=progress)

        def update(done: int, total: int, detail: str):
            progress.setRange(0, max(0, total))
            progress.setValue(done)
            progress.setLabelText(f"{label}\n{detail}")

        progress.setAutoClose(False)
        progress.setAutoReset(False)
        worker = _LayerCreateThread(perform, cancelled=Event(), parent=controller.shell)
        worker.progress.connect(update)
    else:
        worker = _BackgroundCallThread(partial(context.run, operation), parent=controller.shell)
    results, failures = [], []
    worker.succeeded.connect(results.append)
    worker.failed.connect(failures.append)
    worker.finished.connect(loop.quit)
    workers = controller.__dict__.setdefault("_background_workers", set())
    workers.add(worker)
    progress.show()
    worker.start()
    loop.exec()
    worker.wait()
    workers.discard(worker)
    worker.deleteLater()
    progress.close()
    progress.deleteLater()
    if failures:
        raise RuntimeError(failures[0])
    return results[0]


class SendSelectionReviewMixin:
    def _review_package_path(self, order) -> Path:
        identity = f"{order.project_id}/{order.id}/{order.assignee_id}"
        return self.service.data_dir / "review-cache" / sha256(identity.encode()).hexdigest() / "package"

    def return_issued_work(self, order) -> None:
        package = self._review_package_path(order)
        if not package.is_dir():
            self._error("Сначала откройте пакет проверки на этом компьютере")
            return
        self.load_review_return(str(package), discard_after_commit=True)

    def _open_server_review_package(self, order) -> None:
        from threading import Event

        from PyQt6.QtWidgets import QProgressDialog

        from kraken_hub.presentation.qt.parts.layer_create_thread import _LayerCreateThread

        destination = self._review_package_path(order)
        if destination.is_dir():
            self._launch_review_package(destination, project_id=order.project_id)
            return
        pending = self.__dict__.setdefault("_review_package_downloads", set())
        if destination in pending:
            return
        pending.add(destination)
        cancelled = Event()
        dialog = QProgressDialog("Загрузка пакета проверки…", "Отмена", 0, 100, self.shell)
        dialog.setWindowTitle("Загрузка проверки")
        dialog.setAutoClose(False)
        dialog.canceled.connect(cancelled.set)

        def perform(*, progress, cancelled):
            def transfer(done: int, total: int | None) -> None:
                if cancelled.is_set():
                    raise RuntimeError("Загрузка отменена")
                progress(done, total or 0, "Загрузка пакета проверки")

            package = self.service.download_issued_review_package(order, destination, progress=transfer)
            if cancelled.is_set():
                raise RuntimeError("Загрузка отменена")
            return package

        worker = _LayerCreateThread(perform, cancelled=cancelled, parent=self.shell)
        workers = getattr(self, "_background_workers", None)
        if workers is not None:
            workers.add(worker)

        def update_progress(done: int, total: int, _label: str) -> None:
            dialog.setRange(0, 100 if total else 0)
            if total:
                dialog.setValue(min(100, done * 100 // total))

        def succeeded(package: Path) -> None:
            dialog.close()
            self._launch_review_package(package, project_id=order.project_id)

        def failed(message: str) -> None:
            dialog.close()
            if not cancelled.is_set():
                self._error(message)

        def finished() -> None:
            pending.discard(destination)
            if workers is not None:
                workers.discard(worker)

        worker.progress.connect(update_progress)
        worker.succeeded.connect(succeeded)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        dialog.show()

    def _launch_review_package(self, destination: Path, *, project_id: str) -> None:
        images = destination / "images"
        vectors = destination / "vectors"
        if not images.is_dir() or not vectors.is_dir():
            self._error(f"Папка проверки неполная или недоступна: {destination}")
            return
        try:
            project = self.service.get_project(project_id)
        except Exception as exc:
            self._error(str(exc))
            return
        if project is None:
            self._error("Проект выданной проверки недоступен.")
            return
        self._launch_managed_plugin(
            "contour",
            arguments=(
                "--input-dir", str(images),
                "--cif-dir", str(vectors),
                "--output-dir", str(vectors),
                "--kraken-review-manifest", str(destination / "kraken-review.json"),
                "--frames-per-row", str(project.width),
            ),
        )

    def send_selection_for_review(self) -> None:
        workspace = self._workspace
        if workspace is None:
            self.issue_work_dialog(preset_kind="vector_review")
            return
        selection = workspace.matrix_view.selected_coordinates(maximum=self.service.profile.capabilities.max_frames)
        self.issue_work_dialog(
            preset_kind="vector_review",
            image_representation_id=str(workspace.image_representation_combo.currentData() or ""),
            coordinates=selection or None,
        )

    def issue_planned_frames(self, reference: WorkReference) -> bool:
        """Open the card's own layer even when another project is on screen."""
        try:
            if getattr(self.service, "pending_frame_issue", lambda _ref: False)(reference):
                from PyQt6.QtWidgets import QMessageBox

                order = _run_issue_io(
                    self, "Завершение записи ранее подготовленного пакета на накопитель…",
                    partial(self.service.resume_frame_issue, reference),
                )
                QMessageBox.information(self.shell, "Работа выдана", _issued_work_message(order))
                return True
            plan = self.service.get_work_plan(reference.project_id, reference.plan_id)
            if plan is None:
                raise ValueError("План не найден")
            item = plan.item(reference.item_id)
            if item.work_order_ids:
                raise ValueError("Работа по этой карточке уже выдана")
            if len(item.scope.layer_ids) != 1 or not item.scope.frame_ids:
                raise ValueError("Для выдачи выберите задачу с кадрами одного слоя")
            layer_id = item.scope.layer_ids[0]
            representations = self.service.list_representations(reference.project_id, layer_id)
            vector = primary_cif(r for r in representations if r.kind is RepresentationKind.VECTOR)
            images = [r for r in representations if r.kind is RepresentationKind.IMAGE]
            image = next((r for r in images if vector and r.id == vector.source_image_representation_id), None)
            if image is None:
                image = next((r for r in images if r.active), None)
            if image is None and len(images) == 1:
                image = images[0]
            if image is None:
                raise ValueError("Выберите текущее представление изображений в слое задачи")
            wanted = set(item.scope.frame_ids)
            query = partial(self.service.frame_cells, reference.project_id, layer_id, image.id)
            if len(wanted) == 1:
                query = partial(query, frame_id=item.scope.frame_ids[0])
            cells = _run_issue_io(self, "Подготовка выбранных кадров…", query)
            positions = {c.frame_id: (c.x, c.y) for c in cells if c.frame_id in wanted and c.artifact_version_id}
            if missing := len(wanted - positions.keys()):
                raise ValueError(f"В представлении «{image.name}» нет исходных изображений для {missing} кадров задачи")
            return bool(self.issue_work_dialog(
                work_reference=reference, layer_id=layer_id,
                coordinates=tuple(positions[f] for f in item.scope.frame_ids),
                image_representation_id=str(image.id), vector_representation_id=str(vector.id) if vector else "",
                preset_kind="vector_review" if vector else "vectorize",
                initial_assignee=item.assignment.performer_id if item.assignment else "",
                initial_instructions=item.description or item.title,
            ))
        except Exception as exc:
            self._error(str(exc))
            return False

    def issue_work_dialog(
        self, *, preset_kind: str = "vector_review", layer_id: str = "", vector_representation_id: str = "",
        image_representation_id: str = "", coordinates: tuple[tuple[int, int], ...] | None = None,
        work_reference: WorkReference | None = None, initial_assignee: str = "", initial_instructions: str = "",
    ) -> WorkOrder | None:
        from datetime import UTC

        from PyQt6.QtCore import QDateTime
        from PyQt6.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDateTimeEdit,
            QDialog,
            QDialogButtonBox,
            QFileDialog,
            QFormLayout,
            QLineEdit,
            QLabel,
            QMessageBox,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )

        workspace = self._workspace
        project_id = work_reference.project_id if work_reference else str(self._project_id or "")
        selected_layer = layer_id or str(getattr(workspace, "_selected_layer_id", "") if workspace else "")
        if (workspace is None and not work_reference) or not project_id or not selected_layer:
            self._error("Сначала откройте проект и выберите слой.")
            return
        performer_reader = getattr(self.service, "list_project_performers", None)
        performers = performer_reader(project_id) if callable(performer_reader) else self.service.list_performers()
        if not performers:
            self._error("Сначала добавьте исполнителя в разделе «Исполнители».")
            return

        dialog = QDialog(self.shell)
        dialog.setWindowTitle("Выдать работу")
        root = QVBoxLayout(dialog)
        form = QFormLayout()
        plan_box = None
        task_title = None
        criterion = None
        responsible = None
        if coordinates is not None:
            if not coordinates:
                self._error("Выберите хотя бы один кадр")
                return
            if work_reference:
                form.addRow("Задача", QLabel(work_reference.short_label))
            form.addRow("Выбрано кадров", QLabel(str(len(coordinates))))
            preview = ", ".join(f"({x}, {y})" for x, y in coordinates[:6])
            if len(coordinates) > 6:
                preview += f" и ещё {len(coordinates) - 6}"
            form.addRow("Координаты", QLabel(preview))
            if not work_reference:
                plan_box = QComboBox(dialog)
                plan_box.setObjectName("issueWorkPlan")
                plan_box.addItem("Без плана · разовая выдача", None)
                try:
                    for plan_id, title in self.service.work_plan_choices(project_id):
                        plan_box.addItem(title, plan_id)
                except Exception as exc:
                    form.addRow(QLabel(f"Список планов недоступен: {exc}"))
                form.addRow("План", plan_box)
                task_title = QLineEdit(dialog)
                task_title.setObjectName("issueWorkTitle")
                criterion = QLineEdit(dialog)
                criterion.setObjectName("issueAcceptanceCriterion")
                responsible = QComboBox(dialog)
                responsible.addItem("Не назначен", None)
                for person in performers:
                    if person.active and person.principal_id:
                        responsible.addItem(person.name, str(person.id))
                form.addRow("Название задачи", task_title)
                form.addRow("Критерий приёмки", criterion)
                form.addRow("Ответственный", responsible)

                def show_plan_fields():
                    for widget in (task_title, criterion, responsible):
                        form.setRowVisible(widget, plan_box.currentData() is not None)

                plan_box.currentIndexChanged.connect(show_plan_fields)
                show_plan_fields()
        kind_box = QComboBox(dialog)
        image_id = image_representation_id
        vector_id = vector_representation_id
        if vector_representation_id and not image_id:
            vector = self.service.get_representation(project_id, vector_representation_id, layer_id=selected_layer)
            if vector is not None:
                image_id = str(vector.source_image_representation_id or "")
        if not vector_representation_id or not image_id:
            try:
                representations = _run_issue_io(self, "Обновление списка CIF…", partial(
                    self.service.list_representations, project_id, selected_layer,
                ))
                if not image_id:
                    images = [r for r in representations if r.kind is RepresentationKind.IMAGE]
                    image = next((r for r in images if r.active), next(iter(images), None))
                    image_id = str(image.id) if image is not None else ""
                if not vector_representation_id:
                    vector = primary_cif(r for r in representations if r.kind is RepresentationKind.VECTOR)
                    vector_id = str(vector.id) if vector and str(vector.source_image_representation_id) == image_id else ""
            except Exception as exc:
                self._error(str(exc))
                return
        review_coordinates = coordinates
        has_vectors = False
        missing_cif = ()
        if vector_id:
            try:
                if review_coordinates is None:
                    review_coordinates = ()
                    if image_id:
                        cells = _run_issue_io(self, "Подготовка кадров…", partial(
                            self.service.frame_cells, project_id, selected_layer, image_id,
                        ))
                        review_coordinates = tuple((cell.x, cell.y) for cell in cells)
                if review_coordinates:
                    wanted = set(review_coordinates)
                    xs, ys = zip(*wanted)
                    cells = _run_issue_io(self, "Проверка наличия CIF для выбранных кадров…", partial(
                        self.service.frame_cells, project_id, selected_layer, vector_id,
                        bounds=(min(xs), min(ys), max(xs), max(ys)),
                    ))
                    available = {(cell.x, cell.y) for cell in cells if cell.artifact_version_id and cell.sha256}
                    missing_cif = tuple(position for position in review_coordinates if position not in available)
                    has_vectors = not missing_cif
            except Exception as exc:
                self._error(str(exc))
                return
        for label, value in _KIND_CHOICES:
            if coordinates is not None and value == "train":
                continue  # Training exports a complete dataset, not selected frames.
            if value == "vector_review" and not has_vectors:
                continue
            kind_box.addItem(label, value)
        preset_index = kind_box.findData(preset_kind)
        if preset_index >= 0:
            kind_box.setCurrentIndex(preset_index)
        assignee = QComboBox(dialog)
        for performer in performers:
            assignee.addItem(performer.name, str(performer.id))
        if initial_assignee:
            assignee.setCurrentIndex(assignee.findData(str(initial_assignee)))
        instructions = QLineEdit(dialog)
        instructions.setText(initial_instructions)
        instructions.setPlaceholderText("Что нужно сделать")
        due_enabled = QCheckBox("Установить срок", dialog)
        due = QDateTimeEdit(QDateTime.currentDateTime().addDays(7), dialog)
        due.setCalendarPopup(True)
        due.setDisplayFormat("dd.MM.yyyy HH:mm")
        due.setEnabled(False)
        due_enabled.toggled.connect(due.setEnabled)
        placement = QComboBox(dialog)
        for label, value in _PLACEMENT_CHOICES:
            placement.addItem(label, value)
        directory_row = QWidget(dialog)
        directory_layout = QFormLayout(directory_row)
        directory_layout.setContentsMargins(0, 0, 0, 0)
        destination_root = QLineEdit(dialog)
        destination_root.setReadOnly(True)
        choose = QPushButton("Выбрать…", dialog)

        def choose_directory() -> None:
            selected = QFileDialog.getExistingDirectory(
                dialog,
                "Каталог на накопителе",
                destination_root.text(),
                QFileDialog.Option.DontUseNativeDialog,
            )
            if selected:
                destination_root.setText(selected)

        choose.clicked.connect(choose_directory)
        directory_layout.addRow(destination_root, choose)

        def toggle_directory() -> None:
            external = placement.currentData() == "external"
            directory_row.setVisible(external)
            label = form.labelForField(directory_row)
            if label is not None:
                label.setVisible(external)

        placement.currentIndexChanged.connect(lambda _index: toggle_directory())

        def update_placements() -> None:
            server_index = placement.findData("server")
            server_item = placement.model().item(server_index)
            supported = kind_box.currentData() != "stitch"
            server_item.setEnabled(supported)
            server_item.setToolTip("" if supported else "Серверная сшивка пока не поддерживается")
            if not supported and placement.currentData() == "server":
                placement.setCurrentIndex(placement.findData("external"))
            external_item = placement.model().item(placement.findData("external"))
            external_supported = not (
                kind_box.currentData() == "vectorize"
                and getattr(self.service, "is_remote_project", lambda _id: False)(project_id)
            )
            external_item.setEnabled(external_supported)
            external_item.setToolTip("" if external_supported else "Векторизация серверного проекта выполняется по HTTP")
            if not external_supported:
                placement.setCurrentIndex(server_index)

        kind_box.currentIndexChanged.connect(lambda _index: update_placements())
        update_placements()
        launch_now = QCheckBox("Запустить сейчас", dialog)
        form.addRow("Работа", kind_box)
        if missing_cif or (coordinates and not vector_id):
            message = "В выбранном слое нет представления CIF для проверки."
            if missing_cif:
                positions = ", ".join(f"({x}, {y})" for x, y in missing_cif[:8])
                remaining = len(missing_cif) - 8
                if remaining > 0:
                    positions += f" и ещё {remaining}"
                message = f"Проверка недоступна. Нет CIF для кадров {positions}."
            hint = QLabel(message, dialog)
            hint.setWordWrap(True)
            form.addRow(hint)
        form.addRow("Исполнитель", assignee)
        form.addRow("Инструкции", instructions)
        form.addRow(due_enabled, due)
        form.addRow("Куда поместить", placement)
        form.addRow("Каталог накопителя", directory_row)
        form.addRow(launch_now)
        root.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Выдать")
        if plan_box is not None:
            def validate_plan_fields():
                ready = not plan_box.currentData() or (task_title.text().strip() and criterion.text().strip())
                buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(ready))

            plan_box.currentIndexChanged.connect(validate_plan_fields)
            task_title.textChanged.connect(validate_plan_fields)
            criterion.textChanged.connect(validate_plan_fields)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        root.addWidget(buttons)
        toggle_directory()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if placement.currentData() == "external" and not destination_root.text():
            QMessageBox.warning(dialog, "Каталог не выбран", "Выберите каталог на внешнем накопителе.")
            return
        if kind_box.currentData() == "vector_review" and vector_representation_id:
            representation = self.service.get_representation(project_id, vector_representation_id, layer_id=selected_layer)
            if representation is None:
                self._error("Представление CIF больше не доступно.")
                return
            vector_id = vector_representation_id
            image_id = str(representation.source_image_representation_id or image_id)
        if coordinates is None:
            coordinates = (
                review_coordinates if review_coordinates is not None and kind_box.currentData() != "train" else ()
            )
            if not coordinates and image_id and kind_box.currentData() != "train":
                coordinates = tuple(
                    (cell.x, cell.y)
                    for cell in self.service.frame_cells(project_id, selected_layer, image_id)
                )
        try:
            principal = self.session.principal
            if hasattr(self.service, "project_session_principal"):
                principal = self.service.project_session_principal(project_id, principal)
            deadline = due.dateTime().toPyDateTime().astimezone(UTC) if due_enabled.isChecked() else None
            if plan_box is not None and plan_box.currentData():
                plan = self.service.get_work_plan(project_id, plan_box.currentData())
                saved = self.service.mutate_work_plan(
                    principal=principal, project_id=project_id, plan_id=plan.id,
                    expected_revision=plan.revision, operation="add_item", idempotency_key=str(uuid4()),
                    arguments={"item": {"title": task_title.text().strip(), "description": instructions.text(),
                                       "scope": {"layer_ids": [selected_layer], "frame_coordinates": coordinates},
                                       "assignment": {"performer_id": assignee.currentData()},
                                       **({"responsible": {"performer_id": responsible.currentData()}}
                                          if responsible.currentData() else {}),
                                       "criteria": [{"description": criterion.text().strip(), "required": True}]}},
                )
                previous = {item.id for item in plan.items}
                (added,) = (item for item in saved.items if item.id not in previous)
                work_reference = WorkReference(project_id, saved.id, added.id)
            issue = partial(
                self.service.issue_work, principal=principal,
                project_id=project_id,
                layer_id=selected_layer,
                kind=str(kind_box.currentData()),
                placement=str(placement.currentData()),
                assignee_id=str(assignee.currentData()),
                coordinates=tuple(coordinates),
                image_representation_id=image_id,
                vector_representation_id=vector_id,
                instructions=instructions.text(),
                due_at=deadline,
                destination_parent=None if placement.currentData() == "server" else destination_root.text(),
                idempotency_key=f"issue-work:{work_reference.item_id}" if work_reference else str(uuid4()),
                **({"work_reference": work_reference} if work_reference else {}),
            )
            label = (
                f"Запись пакета на накопитель · {destination_root.text()}\nКадров: {len(coordinates)}"
                if placement.currentData() == "external" else f"Выдача работы на сервере · кадров: {len(coordinates)}"
            )
            order = _run_issue_io(self, label, issue, report_progress=kind_box.currentData() == "vector_review")
        except Exception as exc:
            message = str(exc)
            if work_reference:
                message += f"\nКарточка {work_reference.short_label} сохранена. Проверьте состояние выдачи в плане."
            QMessageBox.warning(dialog, "Не удалось выдать работу", message)
            return
        refresh = getattr(self, "my_work_refresh", None)
        if launch_now.isChecked():
            self.open_issued_work(order)
        elif refresh is not None:
            refresh()
        QMessageBox.information(self.shell, "Работа выдана", _issued_work_message(order))
        return order

    def open_issued_work(self, order) -> None:
        from PyQt6.QtWidgets import QMessageBox

        if order.launch_mode == "review-package" and order.placement.value == "server":
            self._open_server_review_package(order)
            return
        destination = Path(order.destination)
        if order.transport == "http" and order.kind.value in {"vectorize", "train"}:
            parameters = {}
            if order.dataset_version_id:
                parameters["dataset_version_id"] = order.dataset_version_id
            try:
                job = self._submit_agent_action(
                    project_id=str(order.project_id),
                    layer_id=str(order.layer_id),
                    source_representation_id=order.image_representation_id or order.vector_representation_id,
                    capability=order.capability,
                    parameters=parameters,
                    coordinates=tuple((cell.x, cell.y) for cell in order.selection.iter_coordinates()),
                )
                self.service.mark_work_running(order, job_id=str(job.id), idempotency_key=str(uuid4()), principal=self.session.principal)
            except Exception as exc:
                self._error(str(exc))
                return
            refresh = getattr(self, "my_work_refresh", None)
            if refresh is not None:
                refresh()
            return
        if order.launch_mode == "contour-job" and (destination / "job.json").is_file():
            result_manifest = destination / "result.json"
            if result_manifest.exists():
                self._error("Результат этой папки уже записан.")
                return
            self._launch_managed_plugin(
                "contour",
                arguments=(
                    "--kraken-job-manifest",
                    str(destination / "job.json"),
                    "--kraken-result-manifest",
                    str(result_manifest),
                    "--kraken-staging-root",
                    str(destination),
                ),
            )
            return
        if order.launch_mode == "review-package":
            self._launch_review_package(destination, project_id=order.project_id)
            return
        if order.launch_mode == "neural-dir":
            self._launch_managed_plugin("neuralimage")
            QMessageBox.information(
                self.shell,
                "Обучение",
                f"Выборка для NeuralImage:\n{destination / 'dataset'}",
            )
            return
        if order.placement.value == "server" or order.transport == "http":
            QMessageBox.information(self.shell, order.kind.title, _issued_work_message(order))
            return
        QMessageBox.information(
            self.shell,
            order.kind.title,
            f"Файлы работы:\n{destination}",
        )

    def cancel_issued_work(self, order) -> None:
        from PyQt6.QtWidgets import QMessageBox

        if (
            QMessageBox.question(self.shell, "Отменить работу", "Отменить выданное задание?")
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            self.service.cancel_work_order(order, idempotency_key=str(uuid4()), principal=self.session.principal)
        except Exception as exc:
            self._error(str(exc))
            return
        refresh = getattr(self, "my_work_refresh", None)
        if refresh is not None:
            refresh()

    def complete_issued_work(self, order) -> None:
        try:
            self.service.complete_work_order(order, idempotency_key=str(uuid4()), principal=self.session.principal)
        except Exception as exc:
            self._error(str(exc))
            return
        refresh = getattr(self, "my_work_refresh", None)
        if refresh is not None:
            refresh()
