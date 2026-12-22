"""Projects: the computed cell check of a matrix tab saved as it is and opened again at once.

A tab gets its project when its cell check finishes: a new folder in the projects folder (beside
karakal.exe), or the folder the operator chose with «Save project as…». The results are written
again after every run of that tab (cells, dirt), the view (drop rules, sets, layer of the matrix)
also when the app closes. Opening a project puts back the layers, the settings and the results of
the run, with no folder scan, no cache lookup and no analysis.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressDialog

from ..core.project_store import (
    PROJECT_SUFFIX,
    RESULTS_FILE,
    VIEW_FILE,
    default_projects_dir,
    find_projects,
    is_project,
    project_folder,
    read_manifest,
    read_results,
    relative_path,
    relocate_state,
    resolve_folder,
    slim_results,
    write_manifest,
    write_results,
)
from ..ui.ui_constants import FOLDER_LABEL_ROLE

_LOGGER = logging.getLogger(__name__)

RECENT_LIMIT = 20
# Results of the run that a project keeps (fields of the matrix tab state).
RESULT_FIELDS = (
    "grid_inspection_results_ready",
    "grid_inspection_payload_by_key",
    "grid_inspection_payloads_by_layer",
    "grid_inspection_payloads_by_model",
    "grid_inspection_payloads_by_pair",
    "grid_inspection_config_payload",
    "grid_inspection_markup_signature",
    "grid_inspection_algorithm_version",
    "grid_inspection_calculation_record_keys",
    "grid_inspection_reference_record_keys",
    "grid_inspection_run_profiles",
)
# How the run is looked at.
# Legacy keys memory_map / memory_map_signature / memory_map_roles from old projects are ignored.
VIEW_FIELDS = (
    "grid_inspection_layer",
    "grid_inspection_model_id",
    "grid_inspection_matrix_selection",
    "excluded_record_keys",
    "frame_sets",
    "gradient_name",
    "matrix_score_view_mode",
    "grid_matrix_fill_mode",
    "cell_size",
)
PATH_KEYS = ("path", "confidence_path", "original_path", "markup_path", "bank_file_path")


def _copy(value):
    """Containers copied two levels deep, so the save thread never iterates a dict the app changes."""

    if isinstance(value, dict):
        return {key: (dict(item) if isinstance(item, dict) else item) for key, item in value.items()}
    if isinstance(value, (set, list)):
        return type(value)(value)
    return value


class _SaveThread(QThread):
    saved = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, folder: Path, manifest: dict, results: dict | None, view: dict, parent=None) -> None:
        super().__init__(parent)
        self._folder = folder
        self._manifest = manifest
        self._results = results
        self._view = view

    def run(self) -> None:
        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            if self._results is not None:
                # Frame results keep only their defect cells: read back in seconds, not minutes.
                write_results(self._folder, slim_results(self._results))
            write_results(self._folder, self._view, VIEW_FILE)
            write_manifest(self._folder, self._manifest)
            self.saved.emit(str(self._folder))
        except Exception as error:  # shown to the operator
            _LOGGER.exception("Saving the project failed")
            self.failed.emit(str(error))


class _OpenReadThread(QThread):
    """Load manifest + pickles off the UI thread so the progress dialog can keep painting."""

    def __init__(self, folder: Path, parent=None) -> None:
        super().__init__(parent)
        self._folder = folder
        self.manifest: dict | None = None
        self.results: dict | None = None
        self.view: dict | None = None
        self.error: str | None = None

    def run(self) -> None:
        try:
            self.manifest = read_manifest(self._folder)
            self.results = read_results(self._folder)
            self.view = read_results(self._folder, VIEW_FILE)
        except Exception as error:  # message shown on the UI thread
            _LOGGER.exception("Reading the project failed")
            self.error = str(error)


class ProjectController(QObject):
    recentChanged = pyqtSignal()
    statusChanged = pyqtSignal(str)
    # A project saved or opened: the home page makes its snapshot a recent selection.
    projectStored = pyqtSignal(str)

    def __init__(self, presenter) -> None:
        super().__init__(presenter)
        self._p = presenter
        self._settings = presenter._settings_service
        self._t = presenter._t
        self._folders: dict[object, Path] = {}
        self._thread: _SaveThread | None = None
        self._pending: tuple | None = None
        self._opening = False
        self._move_legacy_projects()

    def is_opening(self) -> bool:
        """True while a project is being read or applied (blocks another open / analysis / tab close)."""

        return bool(self._opening)

    def _move_legacy_projects(self) -> None:
        """Projects of versions before 0.4.98 lay beside karakal.exe: moved to the data folder once."""

        from ..core.data_folder import legacy_projects_dir, move_projects

        legacy = legacy_projects_dir()
        if legacy is None or self._settings.legacy_projects_moved():
            return
        moved = move_projects(legacy, self.projects_dir())
        if moved:
            recent = [moved.get(path, path) for path in self._settings.load_recent_projects()]
            self._settings.save_recent_projects(recent)
        if not find_projects(legacy):
            self._settings.mark_legacy_projects_moved()
        self._settings.sync()

    def data_folder_changed(self) -> None:
        """The data folder was chosen anew: the home page lists the projects of the new one."""

        self.recentChanged.emit()

    # Folders and the recent list --------------------------------------------------------------

    def projects_dir(self) -> Path:
        return default_projects_dir()

    def project_of(self, state) -> Path | None:
        return self._folders.get(getattr(state, "widget", None))

    def recent(self) -> list[Path]:
        return [Path(path) for path in self._settings.load_recent_projects()]

    def _remember(self, folder: Path) -> None:
        paths = [str(folder)] + [path for path in self._settings.load_recent_projects() if Path(path) != folder]
        self._settings.save_recent_projects(paths[:RECENT_LIMIT])
        self._settings.sync()
        self.recentChanged.emit()

    def forget(self, folder: Path | str) -> None:
        paths = [path for path in self._settings.load_recent_projects() if Path(path) != Path(folder)]
        self._settings.save_recent_projects(paths)
        self.recentChanged.emit()

    # How deep in «Проекты» projects are looked for: «Проекты\Изделие\2026-11\прогон.karakal».
    FOLDER_DEPTH = 4

    def folder_entries(self) -> list[dict]:
        """Every project of the data folder («Проекты» and its subfolders), newest first, with the
        subfolder it lies in; also the ones still beside karakal.exe that could not be moved."""

        from ..core.data_folder import legacy_projects_dir

        root = self.projects_dir()
        legacy = legacy_projects_dir()
        folders = find_projects(root, depth=self.FOLDER_DEPTH) + (find_projects(legacy) if legacy else [])
        entries = []
        for folder in folders:
            entry = {"path": folder, "name": folder.name[: -len(PROJECT_SUFFIX)] if folder.suffix == PROJECT_SUFFIX else folder.name}
            try:
                where = folder.parent.relative_to(root)
                entry["where"] = "" if str(where) == "." else str(where)
            except ValueError:
                entry["where"] = str(folder.parent)
            try:
                manifest = read_manifest(folder)
            except (OSError, ValueError):
                entry["missing"] = True
                entries.append(entry)
                continue
            entry.update(
                saved_at=str(manifest.get("saved_at") or ""),
                frames=int(manifest.get("frames") or 0),
                layers=[str(layer.get("label") or "") for layer in manifest.get("layers") or ()],
            )
            entries.append(entry)
        entries.sort(key=lambda entry: str(entry.get("saved_at") or ""), reverse=True)
        return entries

    def entries(self) -> list[dict]:
        """Projects for the home page: the recent ones first, then the rest of the projects folder."""

        seen: set[str] = set()
        entries = []
        from ..core.data_folder import legacy_projects_dir

        legacy = legacy_projects_dir()
        # Projects that could not be moved from beside karakal.exe are still listed.
        for folder in self.recent() + find_projects(self.projects_dir()) + (find_projects(legacy) if legacy else []):
            key = str(folder).lower()
            if key in seen:
                continue
            seen.add(key)
            entry = {"path": folder, "name": folder.name[: -len(PROJECT_SUFFIX)] if folder.suffix == PROJECT_SUFFIX else folder.name}
            try:
                manifest = read_manifest(folder)
            except (OSError, ValueError):
                entry["missing"] = True
                entries.append(entry)
                continue
            entry.update(
                saved_at=str(manifest.get("saved_at") or ""),
                frames=int(manifest.get("frames") or 0),
                layers=[str(layer.get("label") or "") for layer in manifest.get("layers") or ()],
                algorithm=str(manifest.get("algorithm_version") or ""),
                app_version=str(manifest.get("app_version") or ""),
            )
            entries.append(entry)
        return entries

    # Saving -------------------------------------------------------------------------------------

    def _default_name(self, state) -> str:
        labels = []
        p = self._p
        for row in range(p.folder_list.count()):
            label = str(p.folder_list.item(row).data(FOLDER_LABEL_ROLE) or "")
            if label:
                labels.append(label)
        stamp = datetime.now().strftime("%Y-%m-%d %H-%M")
        return f"{', '.join(labels[:3]) or 'Прогон'} {stamp}"

    def _manifest(self, state, folder: Path) -> dict:
        from ..core.grid_anomaly import GRID_DAMAGE_ALGORITHM_VERSION
        from ..version import APP_VERSION

        p = self._p
        folder_payload = p._build_folder_manager_payload()
        layers = []
        for row, entry in enumerate(folder_payload.get("folders") or ()):
            item = p.folder_list.item(row)
            layer = {"model_id": str(p._model_id_for_folder_item(item) or ""), "label": str(entry.get("label") or "")}
            for key in PATH_KEYS:
                value = str(entry.get(key) or "")
                layer[key] = value
                layer[f"{key}_relative"] = relative_path(value, folder)
            layers.append(layer)
        return {
            "name": folder.name[: -len(PROJECT_SUFFIX)],
            "app_version": APP_VERSION,
            "algorithm_version": str(getattr(state, "grid_inspection_algorithm_version", "") or GRID_DAMAGE_ALGORITHM_VERSION),
            "frames": len(getattr(state.build_result, "records", ()) or ()),
            "layers": layers,
            "folder_manager": folder_payload,
            "build_settings": p._build_build_settings_payload(),
        }

    def _results(self, state) -> dict:
        dirt = getattr(self._p, "_dirt_controller", None)
        return {
            "build_result": state.build_result,
            "tab": {name: _copy(getattr(state, name)) for name in RESULT_FIELDS},
            "dirt": dirt.export_state() if dirt is not None else {},
        }

    def _view(self, state) -> dict:
        dirt = getattr(self._p, "_dirt_controller", None)
        hide_fn = getattr(self._p, "_hide_dirt_errors_enabled", None)
        view_fn = getattr(self._p, "_grid_error_view_mode", None)
        return {
            "tab": {name: _copy(getattr(state, name)) for name in VIEW_FIELDS},
            "dirt_settings": dirt.settings_payload() if dirt is not None else {},
            "hide_dirt_errors": bool(hide_fn()) if callable(hide_fn) else False,
            # «By type» (list) or «By dirt zones» (dirt_tree) view of the error list.
            "error_view": str(view_fn()) if callable(view_fn) else "list",
        }

    def save(self, state=None, *, folder: Path | None = None, results: bool = True, wait: bool = False) -> Path | None:
        """Write the tab's project (its own folder, a new one in the projects folder, or ``folder``)."""

        state = state or self._p._current_tab_state()
        if state is None or not getattr(state.build_result, "records", None):
            return None
        target = folder or self.project_of(state)
        if target is None:
            target = project_folder(self.projects_dir(), self._default_name(state))
        self._folders[state.widget] = target
        if results is False and not (target / RESULTS_FILE).is_file():
            results = True
        job = (target, self._manifest(state, target), self._results(state) if results else None, self._view(state))
        if self._thread is not None:
            # One save at a time; a newer one replaces a waiting one (it carries everything).
            if self._pending is not None and self._pending[2] is not None and job[2] is None:
                job = (job[0], job[1], self._pending[2], job[3])
            self._pending = job
            if wait:
                # The running save first, then this one: both are on disk when save() returns.
                running = self._thread
                running.wait()
                self._thread_done(running)
                started = self._thread
                if started is not None:
                    started.wait()
                    self._thread_done(started)
            return target
        self._start(job, wait=wait)
        return target

    def _start(self, job: tuple, *, wait: bool) -> None:
        folder, manifest, results, view = job
        self.statusChanged.emit(self._t("project.saving", name=folder.name[: -len(PROJECT_SUFFIX)]))
        thread = _SaveThread(folder, manifest, results, view, self)
        thread.saved.connect(self._saved)
        thread.failed.connect(lambda message: self.statusChanged.emit(self._t("project.save_failed", error=message)))
        thread.finished.connect(lambda done=thread: self._thread_done(done))
        self._thread = thread
        thread.start()
        if wait:
            thread.wait()
            # Its «saved» signal reaches the recent list now, not after save() returned.
            QApplication.processEvents()
            self._thread_done(thread)

    def _saved(self, folder: str) -> None:
        path = Path(folder)
        self._remember(path)
        self.projectStored.emit(str(path))
        self.statusChanged.emit(
            self._t("project.saved", name=path.name[: -len(PROJECT_SUFFIX)], time=datetime.now().strftime("%H:%M"))
        )

    def _thread_done(self, thread: _SaveThread | None = None) -> None:
        """A save finished: the next one waiting starts. Called once per save (a save waited for
        is finished here at once; its own «finished» signal then finds it done)."""

        if thread is None or thread is not self._thread:
            return
        self._thread = None
        thread.deleteLater()
        pending, self._pending = self._pending, None
        if pending is not None:
            self._start(pending, wait=False)

    def results_changed(self) -> None:
        """A run of the shown tab finished (cells, dirt): its project follows."""

        state = self._p._current_tab_state()
        if state is not None and getattr(state, "grid_inspection_results_ready", False):
            self.save(state, results=True)

    def save_view(self, *, wait: bool = False) -> None:
        """Rules, sets and the layer of the matrix of every tab that has a project."""

        for state in list(getattr(self._p, "_tab_states", {}).values()):
            if self.project_of(state) is not None:
                self.save(state, results=False, wait=wait)

    def save_as(self) -> Path | None:
        state = self._p._current_tab_state()
        if state is None or not getattr(state.build_result, "records", None):
            QMessageBox.information(self._p._view, self._t("project.title"), self._t("project.nothing_to_save"))
            return None
        parent = QFileDialog.getExistingDirectory(self._p._view, self._t("project.save_as"), str(self.projects_dir()))
        if not parent:
            return None
        return self.save(state, folder=project_folder(parent, self._default_name(state)), wait=True)

    def save_current(self) -> Path | None:
        state = self._p._current_tab_state()
        if state is None or not getattr(state.build_result, "records", None):
            QMessageBox.information(self._p._view, self._t("project.title"), self._t("project.nothing_to_save"))
            return None
        return self.save(state, wait=True)

    def shutdown(self) -> None:
        try:
            self.save_view(wait=True)
        except Exception:  # closing must not fail on a save
            _LOGGER.exception("Saving project views on close failed")
        # Every save still running or waiting is on disk before the app goes.
        while self._thread is not None:
            running = self._thread
            running.wait()
            self._thread_done(running)

    def open_projects_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.projects_dir())))

    # Opening ------------------------------------------------------------------------------------

    def open_dialog(self) -> bool:
        chosen = QFileDialog.getExistingDirectory(self._p._view, self._t("project.open"), str(self.projects_dir()))
        return bool(chosen) and self.open(Path(chosen))

    def open(self, folder: Path | str) -> bool:
        folder = Path(folder)
        p = self._p
        if self._opening:
            QMessageBox.information(p._view, self._t("project.title"), self._t("project.busy_opening"))
            return False
        if p._worker_thread is not None:
            QMessageBox.information(p._view, self._t("project.title"), self._t("project.busy"))
            return False
        if not is_project(folder):
            QMessageBox.warning(p._view, self._t("project.title"), self._t("project.not_a_project", path=str(folder)))
            return False
        self._opening = True
        progress = QProgressDialog(self._t("project.open_progress.read"), self._t("common.cancel"), 0, 100, p._view)
        progress.setWindowTitle(self._t("project.title"))
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.show()
        QApplication.processEvents()
        try:
            thread = _OpenReadThread(folder, self)
            thread.start()
            cancelled = False
            while not thread.wait(40):
                QApplication.processEvents()
                if progress.wasCanceled():
                    cancelled = True
            if thread.error is not None:
                progress.close()
                QMessageBox.warning(
                    p._view, self._t("project.title"), self._t("project.open_failed", error=str(thread.error))
                )
                return False
            if cancelled:
                # Read finished; skip apply so the tab is not left half-applied.
                progress.close()
                return False
            # Apply cannot be cancelled safely — hide the cancel button for UI stages.
            progress.setCancelButton(None)
            progress.setValue(15)
            progress.setLabelText(self._t("project.open_progress.layers"))
            QApplication.processEvents()
            self._apply(folder, thread.manifest or {}, thread.results or {}, thread.view or {}, progress=progress)
        except Exception as error:
            progress.close()
            QMessageBox.warning(p._view, self._t("project.title"), self._t("project.open_failed", error=str(error)))
            return False
        finally:
            self._opening = False
            progress.close()
            QApplication.processEvents()
        self._remember(folder)
        self.projectStored.emit(str(folder))
        self.statusChanged.emit(self._t("project.opened", name=folder.name[: -len(PROJECT_SUFFIX)]))
        return True

    def _progress(self, progress: QProgressDialog | None, value: int, label_key: str) -> None:
        if progress is None:
            return
        progress.setValue(int(value))
        progress.setLabelText(self._t(label_key))
        QApplication.processEvents()

    def _apply(
        self,
        folder: Path,
        manifest: dict,
        results: dict,
        view: dict,
        *,
        progress: QProgressDialog | None = None,
    ) -> None:
        p = self._p
        # Floating matrices belong to the previous run — drop them before the project paints.
        closer = getattr(p, "_close_detached_matrix_windows", None)
        if callable(closer):
            closer()
        self._progress(progress, 18, "project.open_progress.layers")
        # Folders: as they were, else beside the project as they were relative to it.
        path_moves: list[tuple[str, str]] = []
        for layer in manifest.get("layers") or ():
            for key in PATH_KEYS:
                stored = str(layer.get(key) or "")
                found = resolve_folder(stored, str(layer.get(f"{key}_relative") or ""), folder)
                if stored and found != stored:
                    path_moves.append((stored, found))
        folder_payload = relocate_state(dict(manifest.get("folder_manager") or {}), path_moves, {})
        p._clear_folders()
        p._apply_folder_manager_payload(folder_payload, keep_missing=True)
        # Layer ids follow the folders: rename them everywhere when the folders moved.
        id_moves = {}
        for row, layer in enumerate(manifest.get("layers") or ()):
            item = p.folder_list.item(row)
            if item is None:
                continue
            old_id = str(layer.get("model_id") or "")
            new_id = str(p._model_id_for_folder_item(item) or "")
            if old_id and new_id and old_id != new_id:
                id_moves[old_id] = new_id
        results = relocate_state(results, path_moves, id_moves)
        view = relocate_state(view, path_moves, id_moves)
        build_settings = dict(manifest.get("build_settings") or {})
        if build_settings:
            p._apply_build_settings_payload(build_settings)
        dirt = getattr(p, "_dirt_controller", None)
        if dirt is not None and view.get("dirt_settings"):
            dirt.apply_settings(view["dirt_settings"])
        set_hide = getattr(p, "_set_hide_dirt_errors", None)
        if callable(set_hide):
            set_hide(bool(view.get("hide_dirt_errors", False)))
        set_view = getattr(p, "_set_grid_error_view_mode", None)
        if callable(set_view):
            set_view(str(view.get("error_view") or "list"))
        combo = getattr(p, "app_mode_combo", None)
        if combo is not None:
            index = combo.findData("grid_inspection")
            if index >= 0 and combo.currentIndex() != index:
                combo.setCurrentIndex(index)
        p._refresh_folder_rows()
        p._refresh_pair_matrix()
        self._progress(progress, 30, "project.open_progress.matrix")
        p._on_build_finished(results["build_result"])
        self._progress(progress, 55, "project.open_progress.matrix")
        state = p._current_tab_state()
        if state is None:
            return
        for name, value in dict(results.get("tab") or {}).items():
            if name in RESULT_FIELDS:
                setattr(state, name, value)
        # A bank file that is gone or changed since the project was saved: said once, the layer's own bank is used.
        p._bank_controller.check_project_files()
        for name, value in dict(view.get("tab") or {}).items():
            if name in VIEW_FIELDS:
                setattr(state, name, value)
        self._folders[state.widget] = folder
        if not getattr(state, "grid_inspection_markup_signature", ()):
            # A project made by «Compute and export» has no markup: the layers' signature as they are.
            state.grid_inspection_markup_signature = p._grid_markup_signature()
        self._progress(progress, 62, "project.open_progress.matrix")
        p._refresh_grid_inspection_mode_view()
        self._progress(progress, 80, "project.open_progress.dirt")
        if dirt is not None:
            dirt.import_state(dict(results.get("dirt") or {}))
        self._progress(progress, 95, "project.open_progress.dirt")
        frame_sets = getattr(p, "_frame_sets_controller", None)
        if frame_sets is not None:
            frame_sets.refresh()
        p._sync_action_buttons()
        self._progress(progress, 100, "project.open_progress.dirt")
