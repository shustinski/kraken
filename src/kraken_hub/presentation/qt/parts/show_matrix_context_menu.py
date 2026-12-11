"""manager_app: actions of the layer frame matrix."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import mkdtemp
from threading import Event, Thread

from kraken_manager.domain.identity import Permission


class ShowMatrixContextMenuMixin:
    """Host of ``LayerFrameMatrixWidget`` actions: state checks and handlers."""

    def can_assign_work(self) -> bool:
        return getattr(self, "_project_id", None) is not None and self._has_permission(Permission.ASSIGN_WORK)

    def can_open_in_contour(self) -> bool:
        if getattr(self, "_project_id", None) is None:
            return False
        available, _reason = self._action_availability("open_in_contour")
        return available

    def vector_file_for(self, x: int, y: int):
        workspace = getattr(self, "_workspace", None)
        if workspace is None:
            return None
        files = self._active_frame_files(x, y, representation_combo=workspace.vector_representation_combo)
        return next(iter(files), None)

    def _on_matrix_frame_action(self, action_id: str, context) -> None:
        if action_id == "export_files":
            self._export_selected_frame_files(context)
        elif action_id == "open_in_contour":
            self._open_selected_frames_in_contour(context)
        elif action_id == "topology":
            self._open_topology(context)
        elif action_id == "compare_cif":
            self._open_topology(context, compare_versions=True)
        elif action_id == "create_work":
            self._create_work_for_matrix_selection(context)
        elif action_id == "frame_properties":
            workspace = self._workspace
            if workspace is not None:
                workspace.matrix_view.set_selection(type(context.selection).single(context.x, context.y))
            self.show_selected_frame()
        elif action_id == "vector_properties":
            vector_file = self.vector_file_for(context.x, context.y)
            if vector_file is not None:
                self._show_frame_file_properties(*vector_file)

    def _create_work_for_matrix_selection(self, context) -> None:
        from PyQt6.QtWidgets import QMessageBox

        workspace = self._workspace
        if not self.can_assign_work() or workspace is None:
            self._error("Для создания работы нужны права на назначение работ.")
            return
        layer_id = getattr(workspace, "_selected_layer_id", None)
        if not layer_id:
            self._error("Выберите слой для работы.")
            return
        try:
            selection = tuple(context.selection.coordinates(maximum=10_000))
        except ValueError:
            self._error("За один раз можно создать работу максимум по 10 000 кадрам.")
            return
        if not selection:
            self._error("Выберите кадры для работы.")
            return

        choice = QMessageBox(self.shell)
        choice.setWindowTitle("Создать работу по кадрам")
        choice.setText(f"Выбрано кадров: {len(selection)}")
        choice.setInformativeText("Добавьте работу в план проекта или выдайте её исполнителю на USB-накопитель или сервер.")
        plan = choice.addButton("Добавить в план…", QMessageBox.ButtonRole.ActionRole)
        issue = choice.addButton("Выдать сейчас…", QMessageBox.ButtonRole.ActionRole)
        cancel = choice.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        choice.setDefaultButton(plan)
        choice.setEscapeButton(cancel)
        choice.exec()
        if choice.clickedButton() is plan:
            self.open_work_planning(matrix_scope=(str(layer_id), selection))
        elif choice.clickedButton() is issue:
            self.issue_work_dialog(
                layer_id=str(layer_id),
                image_representation_id=str(workspace.image_representation_combo.currentData() or ""),
                coordinates=selection,
            )

    def _open_topology(self, context=None, *, compare_versions=False) -> None:
        from PyQt6 import sip
        from PyQt6.QtWidgets import QApplication, QInputDialog

        from .stage_topology import stage_layer_topology, stage_topology
        from .layer_create_thread import _BackgroundCallThread

        workspace = self._workspace
        if workspace is None:
            return
        contour_available = self.can_open_in_contour()
        if context is not None and not contour_available:
            return
        if context is None and not self._has_permission(Permission.VIEW_PROJECT):
            self._error("Недостаточно прав для просмотра проекта")
            return
        image_id = str(workspace.image_representation_combo.currentData() or "")
        vector_id = str(workspace.vector_representation_combo.currentData() or "")
        if not image_id or (context is not None and not vector_id):
            self._error("Выберите представление изображений" if context is None else "Выберите представления изображений и CIF")
            return
        project_id, layer_id = str(self._project_id), str(workspace._selected_layer_id)
        selection = context.selection if context is not None else None
        cancelled = Event()
        service = self.service
        layer_button = getattr(workspace, "layer_geometry_button", None) if selection is None else None
        if layer_button is not None:
            if not layer_button.isEnabled():
                return
            layer_button.setEnabled(False)
        def prepare():
            if selection is None:
                return stage_layer_topology(service, project_id, layer_id, image_id, vector_id,
                                            cancelled=cancelled.is_set, contour_available=contour_available)
            return stage_topology(service, project_id, layer_id, image_id, vector_id,
                                  tuple(selection.coordinates(maximum=10_000)), cancelled=cancelled.is_set,
                                  compare_versions=compare_versions)
        worker = _BackgroundCallThread(prepare)
        app = QApplication.instance()
        def finish_before_exit():
            cancelled.set()
            worker.wait()
        app.aboutToQuit.connect(finish_before_exit)
        self.shell.destroyed.connect(cancelled.set)
        self._background_workers.add(worker)
        def stale():
            return (cancelled.is_set() or sip.isdeleted(self.shell) or self._project_id != project_id or self._workspace is not workspace
                    or str(workspace._selected_layer_id) != layer_id
                    or str(workspace.image_representation_combo.currentData()) != image_id
                    or str(workspace.vector_representation_combo.currentData() or "") != vector_id)
        def launch(stage):
            if stale():
                if not isinstance(stage, list):
                    stage.cleanup()
                return
            if isinstance(stage, list):
                from kraken_hub.presentation.qt.computed_stitch_dialog import MosaicBlockDialog
                chosen = stage[0]
                if len(stage) > 1:
                    labels = [f"{m.plan['id']} · ревизия {m.plan['revision']}" for m in stage]
                    label, ok = QInputDialog.getItem(self.shell, "Геометрия слоя", "План сшивки", labels, 0, False)
                    if not ok or stale():
                        return
                    chosen = stage[labels.index(label)]
                viewer = MosaicBlockDialog.for_result(service, project_id, chosen.job_id, chosen.plan,
                                                      workspace, self._background_workers)
                from PyQt6.QtCore import Qt
                viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                viewer.setWindowTitle("Геометрия слоя · сшитая мозаика")
                viewer.show()
                return
            root = Path(stage.name)
            try:
                process = self._launch_managed_plugin("contour", arguments=(
                    "--input-dir", str(root / "images"), "--cif-dir", str(root / "vectors"), "--topology",
                    *self._frames_per_row_arguments()))
            except (OSError, RuntimeError, ValueError) as exc:
                stage.cleanup()
                self._error(str(exc))
                return
            if process is None:
                stage.cleanup()
                return
            if selection is None:
                self.shell.statusBar().showMessage(
                    "Для выбранных версий нет готовой мозаики. Кадры слоя открыты в Contour.", 10000)
            def cleanup():
                try:
                    process.wait()
                finally:
                    stage.cleanup()
            Thread(target=cleanup, name="contour-geometry-cleanup", daemon=True).start()
        worker.succeeded.connect(launch)
        def failed(message):
            if not stale():
                self._error(message)
        def finished():
            self._background_workers.discard(worker)
            if layer_button is not None and not sip.isdeleted(layer_button):
                layer_button.setEnabled(True)
            app.aboutToQuit.disconnect(finish_before_exit)
            if not sip.isdeleted(self.shell):
                self.shell.destroyed.disconnect(cancelled.set)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        self.shell.statusBar().showMessage("Подготовка кадров и версий CIF…", 5000)

    def _open_selected_frames_in_contour(self, context) -> None:
        workspace = self._workspace
        if workspace is None or self._project_id is None:
            return
        available, reason = self._action_availability("open_in_contour")
        if not available:
            self._error(reason)
            return
        image_id = str(workspace.image_representation_combo.currentData() or "")
        vector_id = str(workspace.vector_representation_combo.currentData() or "")
        if not image_id:
            self._error("Выберите слой изображений для открытия в Contour.")
            return
        stage: Path | None = None
        image_count = 0
        vector_count = 0
        try:
            stage = Path(mkdtemp(prefix="kraken-contour-selection-"))
            images = stage / "images"
            vectors = stage / "vectors"
            images.mkdir()
            vectors.mkdir()
            for x, y in context.selection.coordinates(maximum=10_000):
                for _label, series, version in self._active_frame_files(x, y):
                    representation_id = str(series.representation_id or "")
                    if representation_id == image_id:
                        suffix = Path(version.filename).suffix
                        if not suffix:
                            raise ValueError(f"У изображения {x}_{y} нет расширения файла.")
                        destination = images / f"{x}_{y}{suffix}"
                        image_count += 1
                    elif representation_id == vector_id and vector_id:
                        destination = vectors / f"{x}_{y}.cif"
                        vector_count += 1
                    else:
                        continue
                    self.service.export_artifact_version(self._project_id, version, destination)
            if not image_count:
                raise ValueError("У выбранных кадров нет доступных изображений.")
            arguments = ("--input-dir", str(images), *self._frames_per_row_arguments())
            if vector_count:
                arguments += ("--cif-dir", str(vectors))
            process = self._launch_managed_plugin("contour", arguments=arguments)
            if process is None:
                shutil.rmtree(stage)
                return
        except (OSError, RuntimeError, ValueError) as exc:
            if stage is not None:
                shutil.rmtree(stage)
            self._error(str(exc))
            return
        assert stage is not None

        def remove_stage_after_exit() -> None:
            process.wait()
            shutil.rmtree(stage)

        Thread(target=remove_stage_after_exit, name="contour-selection-cleanup", daemon=True).start()
        self.shell.statusBar().showMessage(f"Contour открыт с выбранными кадрами ({image_count}).", 10000)
