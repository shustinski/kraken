"""Detached matrix windows: own layer selection, shared analysis, cleanup."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QPoint, QSettings
from PyQt6.QtWidgets import QApplication

from karakal.core.dirt_regions import DirtRegion, FrameDirtResult
from karakal.ui.ui_constants import GRID_MATRIX_FILL_DIRT, GRID_MATRIX_FILL_ERRORS


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _dirt_region(*, peak: float, dirtiness: float | None = None, level: str = "heavy") -> DirtRegion:
    dirt = float(dirtiness if dirtiness is not None else peak)
    return DirtRegion(
        id=1,
        level=level,
        dirtiness=dirt,
        peak=float(peak),
        bbox=(0, 0, 10, 10),
        contour=((0, 0), (10, 0), (10, 10), (0, 10)),
        parts=1,
        area_px=100,
        dirty_area_px=80,
        edge=False,
    )


def _dirt_frame(*regions: DirtRegion, frame_id: str = "frame_0001") -> FrameDirtResult:
    return FrameDirtResult(
        frame_id=frame_id,
        mask_path="",
        confidence_path="",
        width=100,
        height=100,
        used_confidence=False,
        regions=tuple(regions),
    )


def _widget(tmp_path, qtbot):
    from karakal.app.main_window import KarakalWidget
    from karakal.core.domain import BuildResult, FrameRecord, ModelSpec

    widget = KarakalWidget(settings=QSettings(str(tmp_path / "karakal.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(widget)
    presenter = widget._presenter
    # Force grid-inspection mode without a full folder scan.
    combo = widget.app_mode_combo
    index = combo.findData("grid_inspection")
    if index >= 0:
        combo.setCurrentIndex(index)
    records = (
        FrameRecord("frame_0001", "frame_0001.png"),
        FrameRecord("frame_0002", "frame_0002.png"),
    )
    specs = (
        ModelSpec(model_id="ones", display_name="Ones", mask_folder=str(tmp_path / "ones")),
        ModelSpec(model_id="zeros", display_name="Zeros", mask_folder=str(tmp_path / "zeros")),
    )
    # Ensure a matrix tab state exists.
    if presenter._current_tab_state() is None:
        presenter._on_build_finished(
            BuildResult(records=records, model_specs=specs, scores_computed=False)
        )
    state = presenter._current_tab_state()
    assert state is not None
    state.build_result = BuildResult(
        records=records,
        model_specs=specs,
        scores_computed=True,
    )
    state.grid_inspection_results_ready = True
    state.grid_inspection_matrix_selection = "ones"
    state.grid_inspection_payloads_by_model = {
        "ones": {
            "binary": {
                "frame_0001": SimpleNamespace(score=0.2, cells_trimmed=False),
                "frame_0002": SimpleNamespace(score=0.1, cells_trimmed=False),
            }
        },
        "zeros": {
            "binary": {
                "frame_0001": SimpleNamespace(score=0.8, cells_trimmed=False),
                "frame_0002": SimpleNamespace(score=0.7, cells_trimmed=False),
            }
        },
    }
    state.grid_matrix_fill_mode = GRID_MATRIX_FILL_ERRORS
    return widget, presenter, state


def test_two_detached_matrices_keep_independent_selection(tmp_path, qtbot, qapp) -> None:
    widget, presenter, state = _widget(tmp_path, qtbot)
    first = presenter._open_detached_matrix_window(selection="ones")
    second = presenter._open_detached_matrix_window(selection="zeros")
    assert first is not None and second is not None
    assert first.selection() == "ones"
    assert second.selection() == "zeros"
    assert state.grid_inspection_matrix_selection == "ones"
    # Changing the floating window must not rewrite the tab selection.
    second.set_selection("ones")
    presenter._on_detached_matrix_selection_changed(second, "ones")
    second.set_selection("zeros")
    presenter._refresh_detached_matrix_window(second)
    assert second.selection() == "zeros"
    assert state.grid_inspection_matrix_selection == "ones"
    assert first.matrix_view is not second.matrix_view
    presenter._close_detached_matrix_windows()


def test_detached_fill_mode_dirt(tmp_path, qtbot, qapp) -> None:
    _widget_pair = _widget(tmp_path, qtbot)
    widget, presenter, state = _widget_pair
    window = presenter._open_detached_matrix_window(selection="ones")
    assert window is not None
    window.set_fill_mode(GRID_MATRIX_FILL_DIRT)
    assert window.fill_mode() == GRID_MATRIX_FILL_DIRT
    assert window.matrix_view.grid_matrix_fill_mode() == GRID_MATRIX_FILL_DIRT
    # Tab fill stays whatever it was.
    assert str(getattr(state, "grid_matrix_fill_mode", "")) == GRID_MATRIX_FILL_ERRORS
    presenter._close_detached_matrix_windows()


def test_refresh_after_dirt_updates_detached(tmp_path, qtbot, qapp) -> None:
    widget, presenter, state = _widget(tmp_path, qtbot)
    window = presenter._open_detached_matrix_window(selection="ones")
    assert window is not None
    window.set_fill_mode(GRID_MATRIX_FILL_DIRT)
    view = window.matrix_view
    view.set_dirt_peaks({"frame_0001": 0.1})
    presenter._refresh_all_detached_matrix_windows()
    # Peaks may be empty without dirt controller results — refresh must not crash and keep selection.
    assert window.selection() == "ones"
    dirt = getattr(presenter, "_dirt_controller", None)
    assert dirt is not None
    dirt._results = {
        "ones": {"frame_0001": _dirt_frame(_dirt_region(peak=0.9))},
    }
    dirt.refresh_views()
    assert view._dirt_peak_by_key.get("frame_0001") == pytest.approx(0.9)
    presenter._close_detached_matrix_windows()


def test_detached_dirt_peaks_follow_window_layer(tmp_path, qtbot, qapp) -> None:
    """Tab shows layer A, detached window layer B — after refresh_views window keeps B peaks."""

    widget, presenter, state = _widget(tmp_path, qtbot)
    state.grid_inspection_matrix_selection = "ones"
    dirt = presenter._dirt_controller
    dirt._results = {
        "ones": {
            "frame_0001": _dirt_frame(_dirt_region(peak=0.2, level="light")),
            "frame_0002": _dirt_frame(_dirt_region(peak=0.1, level="light"), frame_id="frame_0002"),
        },
        "zeros": {
            "frame_0001": _dirt_frame(_dirt_region(peak=0.95, level="heavy")),
            "frame_0002": _dirt_frame(_dirt_region(peak=0.8, level="heavy"), frame_id="frame_0002"),
        },
    }
    window = presenter._open_detached_matrix_window(selection="zeros")
    assert window is not None
    window.set_fill_mode(GRID_MATRIX_FILL_DIRT)
    dirt.refresh_views()
    assert window.selection() == "zeros"
    assert window.matrix_view._dirt_peak_by_key.get("frame_0001") == pytest.approx(0.95)
    # Tab layer stays ones: its peaks must not overwrite the window.
    tab_peaks = dirt.frame_dirt_peaks(layers=("ones",))
    assert tab_peaks.get("frame_0001") == pytest.approx(0.2)
    presenter._close_detached_matrix_windows()


def test_hide_dirt_errors_refreshes_detached(tmp_path, qtbot, qapp) -> None:
    """resultsChanged rebuilds detached only when hide-dirt is on; toggle always rebuilds once."""

    widget, presenter, state = _widget(tmp_path, qtbot)
    presenter._set_hide_dirt_errors(False)
    window = presenter._open_detached_matrix_window(selection="zeros")
    assert window is not None
    rebuilds: list[str] = []
    original_refresh = presenter._refresh_detached_matrix_windows_for_dirt_filter
    original_payloads = presenter._unified_payloads_for_matrix_selection
    set_records_calls: list[int] = []
    original_set_records = window.matrix_view.set_records

    def _spy_refresh() -> None:
        rebuilds.append("refresh")
        original_refresh()

    def _spy_payloads(tab_state, selection):
        rebuilds.append(f"payloads:{selection}")
        return original_payloads(tab_state, selection)

    def _spy_set_records(*args, **kwargs):
        set_records_calls.append(1)
        return original_set_records(*args, **kwargs)

    presenter._refresh_detached_matrix_windows_for_dirt_filter = _spy_refresh  # type: ignore[method-assign]
    presenter._unified_payloads_for_matrix_selection = _spy_payloads  # type: ignore[method-assign]
    window.matrix_view.set_records = _spy_set_records  # type: ignore[method-assign]
    try:
        rebuilds.clear()
        presenter._on_dirt_results_changed()
        assert rebuilds == []

        presenter._set_hide_dirt_errors(True)
        rebuilds.clear()
        set_records_calls.clear()
        presenter._on_dirt_results_changed()
        assert rebuilds.count("refresh") == 1
        assert any(item.startswith("payloads:zeros") for item in rebuilds)
        assert set_records_calls == []

        rebuilds.clear()
        set_records_calls.clear()
        presenter._on_hide_dirt_errors_toggled(False)
        assert rebuilds.count("refresh") == 1
        assert set_records_calls == []
    finally:
        presenter._refresh_detached_matrix_windows_for_dirt_filter = original_refresh  # type: ignore[method-assign]
        presenter._unified_payloads_for_matrix_selection = original_payloads  # type: ignore[method-assign]
        window.matrix_view.set_records = original_set_records  # type: ignore[method-assign]
        presenter._set_hide_dirt_errors(False)
    assert window.selection() == "zeros"
    presenter._close_detached_matrix_windows()


def test_dirt_filter_payload_replace_drops_vanished_detached_key(tmp_path, qtbot, qapp) -> None:
    """Full filter projection must remove keys that left the unified payloads (not merge-only)."""

    from PyQt6.QtGui import QPixmap

    from karakal.core.grid_anomaly import GridFrameAnalysisResult

    widget, presenter, state = _widget(tmp_path, qtbot)
    presenter._set_hide_dirt_errors(False)
    window = presenter._open_detached_matrix_window(selection="zeros")
    assert window is not None
    view = window.matrix_view
    gone = "frame_0001"
    stay = "frame_0002"
    result = GridFrameAnalysisResult(
        frame_id=stay,
        frame_path="",
        image_width=10,
        image_height=10,
        grid_rows=1,
        grid_cols=1,
        detected_cells=0,
        total_expected_cells=0,
        normal_cells=0,
        suspicious_cells=0,
        broken_cells=0,
        missing_cells=0,
        artifact_cells=0,
        damage_score=0.4,
        severity_level="normal",
        per_cell_results=(),
    )
    view.set_grid_inspection_visual_mode(True, refresh=False)
    view._grid_inspection_payload_by_key = {
        gone: (QPixmap(), result),
        stay: (QPixmap(), result),
    }
    original_unified = presenter._unified_payloads_for_matrix_selection
    scroll_before = (view.horizontalScrollBar().value(), view.verticalScrollBar().value())
    set_records_calls: list[int] = []
    original_set_records = view.set_records

    def _spy_set_records(*args, **kwargs):
        set_records_calls.append(1)
        return original_set_records(*args, **kwargs)

    view.set_records = _spy_set_records  # type: ignore[method-assign]
    try:
        # Direct API: full projection drops vanished keys; streaming merge does not.
        view.update_grid_inspection_payloads({stay: (QPixmap(), result)}, replace=False)
        assert stay in view._grid_inspection_payload_by_key
        view._grid_inspection_payload_by_key = {
            gone: (QPixmap(), result),
            stay: (QPixmap(), result),
        }
        view.update_grid_inspection_payloads({stay: (QPixmap(), result)}, replace=True)
        actual = view._grid_inspection_payload_by_key
        assert gone not in actual
        assert list(actual) == [stay]

        view.update_grid_inspection_payloads({gone: (QPixmap(), result)})
        assert gone in view._grid_inspection_payload_by_key
        assert stay in view._grid_inspection_payload_by_key

        view.update_grid_inspection_payloads({}, replace=True)
        assert view._grid_inspection_payload_by_key == {}

        # Filter path wires replace=True through the detached helper.
        view._grid_inspection_payload_by_key = {
            gone: (QPixmap(), result),
            stay: (QPixmap(), result),
        }

        def _project_pix(_state, selection):
            assert selection == "zeros"
            return {stay: (QPixmap(), result)}

        presenter._unified_payloads_for_matrix_selection = _project_pix  # type: ignore[method-assign]
        presenter._refresh_detached_matrix_window_payloads(window)
        assert gone not in view._grid_inspection_payload_by_key
        assert stay in view._grid_inspection_payload_by_key
        assert set_records_calls == []
        assert (view.horizontalScrollBar().value(), view.verticalScrollBar().value()) == scroll_before
    finally:
        presenter._unified_payloads_for_matrix_selection = original_unified  # type: ignore[method-assign]
        view.set_records = original_set_records  # type: ignore[method-assign]
        presenter._set_hide_dirt_errors(False)
    presenter._close_detached_matrix_windows()


def test_class_conflict_uses_window_selection(tmp_path, qtbot, qapp) -> None:
    from karakal.core.grid_anomaly import GridFrameAnalysisResult

    widget, presenter, state = _widget(tmp_path, qtbot)
    seen: list[str] = []
    original = presenter._layer_conflict_marks

    def _spy(tab_state, model_id, frame_keys=None):
        seen.append(str(model_id))
        return original(tab_state, model_id, frame_keys)

    presenter._layer_conflict_marks = _spy  # type: ignore[method-assign]
    result = GridFrameAnalysisResult(
        frame_id="frame_0001",
        frame_path="",
        image_width=10,
        image_height=10,
        grid_rows=1,
        grid_cols=1,
        detected_cells=0,
        total_expected_cells=0,
        normal_cells=0,
        suspicious_cells=0,
        broken_cells=0,
        missing_cells=0,
        artifact_cells=0,
        damage_score=0.0,
        severity_level="normal",
        per_cell_results=(),
    )
    try:
        presenter._with_stored_class_conflict(result, state, "frame_0001", matrix_selection="zeros")
    finally:
        presenter._layer_conflict_marks = original  # type: ignore[method-assign]
    assert seen == ["zeros"]
    # Tab selection remains ones — window path must not fall back to it.
    assert state.grid_inspection_matrix_selection == "ones"


def test_detached_refresh_applies_layout_change(tmp_path, qtbot, qapp) -> None:
    """Changing cell_size / frames_per_row must rebuild the detached window layout."""

    from dataclasses import replace

    widget, presenter, state = _widget(tmp_path, qtbot)
    window = presenter._open_detached_matrix_window(selection="ones")
    assert window is not None
    view = window.matrix_view
    assert view._built_layout_signature == view._scene_layout_signature()
    before_positions = dict(view._record_positions)

    old_size = int(getattr(state, "cell_size", view._cell_size) or view._cell_size)
    state.cell_size = old_size + 24
    old_fpr = max(1, int(state.layout_config.frames_per_row) or 8)
    state.layout_config = replace(state.layout_config, frames_per_row=1 if old_fpr != 1 else 2)

    presenter._refresh_detached_matrix_window(window)
    assert view._cell_size == state.cell_size
    assert view._built_layout_signature == view._scene_layout_signature()
    assert view._built_layout_signature is not None
    assert int(view._layout_config.frames_per_row) == int(state.layout_config.frames_per_row)
    # Same two frames, different row width → at least one cell moves.
    assert view._record_positions
    assert view._record_positions != before_positions
    presenter._close_detached_matrix_windows()


def test_detached_context_menu_uses_owner_tab_state(tmp_path, qtbot, qapp) -> None:
    widget, presenter, state = _widget(tmp_path, qtbot)
    window = presenter._open_detached_matrix_window(selection="ones")
    assert window is not None
    owner = presenter._state_for_detached_window(window)
    assert owner is state
    foreign = SimpleNamespace(widget=object(), excluded_record_keys=set())
    captured: list[object] = []
    original_menu = presenter._on_matrix_context_menu
    original_current = presenter._current_tab_state
    original_sender = presenter.sender

    def _capture(menu_state, record, global_pos, matrix_view=None):
        captured.append(menu_state)

    presenter._on_matrix_context_menu = _capture  # type: ignore[method-assign]
    presenter._current_tab_state = lambda: foreign  # type: ignore[method-assign]
    presenter.sender = lambda: window.matrix_view  # type: ignore[method-assign]
    try:
        # Direct call: same path as the context-menu slot, without opening a real QMenu.
        presenter._on_grid_inspection_context_menu(state.build_result.records[0], QPoint(1, 1))
    finally:
        presenter._on_matrix_context_menu = original_menu  # type: ignore[method-assign]
        presenter._current_tab_state = original_current  # type: ignore[method-assign]
        presenter.sender = original_sender  # type: ignore[method-assign]
    assert captured and captured[0] is owner
    assert captured[0] is not foreign
    # Exclusion from the owner tab must update that tab and its detached view.
    record = state.build_result.records[0]
    presenter._set_validation_exclusions(owner, (record,), exclude=True)
    assert str(record.key) in owner.excluded_record_keys
    assert str(record.key) in window.matrix_view._excluded_record_keys
    presenter._close_detached_matrix_windows()


def test_close_tab_closes_detached(tmp_path, qtbot, qapp) -> None:
    widget, presenter, state = _widget(tmp_path, qtbot)
    window = presenter._open_detached_matrix_window(selection="ones")
    assert window is not None
    assert presenter._detached_matrix_windows
    # Same cleanup path as ``_close_matrix_tab`` without tearing down the only tab (Qt-unstable in suite).
    presenter._close_detached_matrix_windows(tab_widget=state.widget)
    assert presenter._detached_matrix_windows == []


def test_close_project_path_closes_detached(tmp_path, qtbot, qapp) -> None:
    widget, presenter, state = _widget(tmp_path, qtbot)
    window = presenter._open_detached_matrix_window(selection="ones")
    assert window is not None
    presenter._close_detached_matrix_windows()
    assert presenter._detached_matrix_windows == []


def test_two_details_dialogs_smoke(tmp_path, qtbot, qapp) -> None:
    widget, presenter, state = _widget(tmp_path, qtbot)
    records = tuple(state.build_result.records)
    presenter._open_record_details(records[0], state, matrix_selection="ones")
    presenter._open_record_details(records[1], state, matrix_selection="zeros")
    assert len(presenter._details_dialogs) >= 2
    presenter._close_all_details_dialogs()
    assert presenter._details_dialogs == []
