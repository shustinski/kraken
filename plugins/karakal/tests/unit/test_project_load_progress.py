"""Project open progress: background read, re-entry guard, progress lifecycle."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication, QMessageBox

from karakal.core.domain import BuildResult, FrameRecord, ModelSpec
from karakal.core.project_store import PROJECT_SUFFIX, VIEW_FILE, project_folder, write_manifest, write_results
from karakal.ui.ui_constants import GRID_MATRIX_FILL_DIRT


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _widget(tmp_path, qtbot, name: str = "p4"):
    from karakal.app.main_window import KarakalWidget

    widget = KarakalWidget(settings=QSettings(str(tmp_path / f"{name}.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(widget)
    return widget, widget._presenter


def _tiny_project(tmp_path: Path) -> Path:
    folder = project_folder(tmp_path, "p4_tiny")
    records = (FrameRecord("frame_0001", "frame_0001.png"),)
    specs = (ModelSpec(model_id="ones", display_name="Ones", mask_folder=str(tmp_path / "ones")),)
    build = BuildResult(records=records, model_specs=specs, scores_computed=True)
    write_manifest(
        folder,
        {
            "name": "p4_tiny",
            "frames": 1,
            "layers": [{"model_id": "ones", "label": "Ones", "path": str(tmp_path / "ones"), "path_relative": ""}],
            "folder_manager": {"folders": [{"label": "Ones", "path": str(tmp_path / "ones"), "checked": True}]},
            "build_settings": {},
        },
    )
    write_results(
        folder,
        {
            "build_result": build,
            "tab": {
                "grid_inspection_results_ready": True,
                "grid_inspection_payload_by_key": {},
                "grid_inspection_payloads_by_layer": {},
                "grid_inspection_payloads_by_model": {"ones": {"binary": {}}},
                "grid_inspection_payloads_by_pair": {},
                "grid_inspection_config_payload": {},
                "grid_inspection_markup_signature": (),
                "grid_inspection_algorithm_version": "",
                "grid_inspection_calculation_record_keys": (),
                "grid_inspection_reference_record_keys": (),
                "grid_inspection_run_profiles": {},
            },
            "dirt": {},
        },
    )
    write_results(
        folder,
        {
            "tab": {
                "grid_inspection_layer": "binary",
                "grid_inspection_model_id": "ones",
                "grid_inspection_matrix_selection": "ones",
                "excluded_record_keys": set(),
                "gradient_name": "",
                "matrix_score_view_mode": "relative",
                "grid_matrix_fill_mode": GRID_MATRIX_FILL_DIRT,
                "cell_size": 32,
            },
            "dirt_settings": {},
            "hide_dirt_errors": False,
            "error_view": "list",
        },
        VIEW_FILE,
    )
    return folder


def test_open_progress_reaches_end_and_keeps_fill_mode(tmp_path, qtbot, qapp) -> None:
    widget, presenter = _widget(tmp_path, qtbot)
    folder = _tiny_project(tmp_path)
    projects = presenter._project_controller
    seen: list[tuple[int, str]] = []
    original = projects._progress

    def _spy(progress, value, label_key):
        seen.append((int(value), str(label_key)))
        return original(progress, value, label_key)

    projects._progress = _spy  # type: ignore[method-assign]
    try:
        assert projects.open(folder)
    finally:
        projects._progress = original  # type: ignore[method-assign]
    assert seen and seen[-1][0] >= 100
    assert any(key.endswith(".read") or key.endswith(".layers") or key.endswith(".matrix") or key.endswith(".dirt") for _v, key in seen)
    state = presenter._current_tab_state()
    assert state is not None
    assert str(getattr(state, "grid_matrix_fill_mode", "")) == GRID_MATRIX_FILL_DIRT
    assert not projects.is_opening()


def test_open_failed_message_and_usable_afterward(tmp_path, qtbot, qapp, monkeypatch) -> None:
    from karakal.core.project_store import PROJECT_SCHEMA

    widget, presenter = _widget(tmp_path, qtbot)
    folder = tmp_path / f"broken{PROJECT_SUFFIX}"
    folder.mkdir()
    (folder / "project.json").write_text(
        '{"schema":"%s","name":"broken","frames":0,"layers":[]}' % PROJECT_SCHEMA,
        encoding="utf-8",
    )
    (folder / "results.pickle").write_bytes(b"not-a-pickle")
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: warnings.append(str(args[2] if len(args) > 2 else "")),
    )
    assert presenter._project_controller.open(folder) is False
    assert warnings
    assert not presenter._project_controller.is_opening()
    assert presenter._project_controller.open(_tiny_project(tmp_path / "good"))


def test_reentrant_open_rejected(tmp_path, qtbot, qapp, monkeypatch) -> None:
    widget, presenter = _widget(tmp_path, qtbot)
    projects = presenter._project_controller
    projects._opening = True
    infos: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: infos.append("busy"))
    assert projects.open(_tiny_project(tmp_path)) is False
    assert infos
    projects._opening = False


def test_analysis_blocked_while_opening(tmp_path, qtbot, qapp, monkeypatch) -> None:
    widget, presenter = _widget(tmp_path, qtbot)
    presenter._project_controller._opening = True
    infos: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: infos.append("busy"))
    state = SimpleNamespace(build_result=BuildResult(records=(), model_specs=()), excluded_record_keys=set())
    presenter._start_compute_grid_inspection(state)  # type: ignore[arg-type]
    assert infos
    presenter._project_controller._opening = False
