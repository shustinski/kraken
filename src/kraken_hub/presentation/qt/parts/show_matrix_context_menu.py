"""manager_app: actions of the layer frame matrix."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import mkdtemp
from threading import Thread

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
        elif action_id == "assign_work":
            self.send_selection_for_review()
        elif action_id == "create_planned_work":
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
        workspace = self._workspace
        if not self.can_assign_work() or workspace is None:
            self._error("Для создания задачи нужны права на назначение работ.")
            return
        layer_id = getattr(workspace, "_selected_layer_id", None)
        if not layer_id:
            self._error("Выберите слой для задачи.")
            return
        try:
            selection = tuple(context.selection.coordinates(maximum=10_000))
        except ValueError as exc:
            self._error(str(exc))
            return
        if selection:
            self.open_work_planning(matrix_scope=(str(layer_id), selection))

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
