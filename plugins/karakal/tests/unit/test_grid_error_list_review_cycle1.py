"""Лёгкие unit-тесты правок после ревью (циклы 1–2) — без KarakalWidget / полного UI."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

from PyQt6.QtCore import QSignalBlocker
from PyQt6.QtWidgets import QApplication, QComboBox

from karakal.app import batch_controller
from karakal.app.presenter import PAIR_MARKS_LAYER, KarakalPresenter
from karakal.ui.ui_constants import GRID_INSPECTION_ERROR_TYPE_OPTIONS, grid_inspection_error_type_icon


def _bind(*names: str) -> type:
    """Stub that carries selected KarakalPresenter methods without constructing QObject."""

    attrs = {name: getattr(KarakalPresenter, name) for name in names}
    return type("PresenterStub", (), attrs)


def test_cancel_rebuilds_unified_even_when_payload_already_filled() -> None:
    """Deferred cancel must always re-project layers (bug: skipped when payload non-empty)."""

    Stub = _bind("_on_grid_inspection_cancelled")
    presenter = Stub()
    matrix_view = SimpleNamespace(set_processing_keys=MagicMock())
    unified_view = SimpleNamespace(
        update_grid_inspection_payloads=MagicMock(),
        set_processing_keys=MagicMock(),
    )
    binary_view = SimpleNamespace(
        update_grid_inspection_payloads=MagicMock(),
        set_processing_keys=MagicMock(),
    )
    rebuilt = {"frame-0": object(), "frame-1": object()}
    binary_layer = {"frame-0": object(), "frame-1": object()}
    state = SimpleNamespace(
        grid_inspection_payloads_by_layer={"binary": binary_layer},
        grid_inspection_payload_by_key={"frame-0": object()},
        grid_inspection_results_ready=True,
        processing_state_by_key={"frame-0": "running"},
        matrix_view=matrix_view,
    )
    presenter._active_request_generation = 7
    presenter._active_grid_pair_only = True
    presenter._grid_streaming_unified = {"x": 1}
    presenter._active_compute_state = state
    presenter._active_processing_keys = {"frame-0"}
    presenter._is_active_request_generation = lambda generation: generation in (None, 7)
    presenter._show_progress_bar = MagicMock()
    presenter._shown_grid_pair = MagicMock(return_value=None)
    presenter._grid_inspection_layer_keys = lambda: ("binary", "confidence")
    presenter._unified_grid_payloads_for_keys = MagicMock(return_value=rebuilt)
    presenter._refresh_grid_inspection_errors_panel = MagicMock()
    presenter._grid_inspection_views = lambda: {"unified": unified_view, "binary": binary_view}
    presenter._sync_action_buttons = MagicMock()

    presenter._on_grid_inspection_cancelled(generation=7)

    presenter._unified_grid_payloads_for_keys.assert_called_once()
    args, _kwargs = presenter._unified_grid_payloads_for_keys.call_args
    merge_layers, frame_keys = args
    assert set(frame_keys) == {"frame-0", "frame-1"}
    assert PAIR_MARKS_LAYER in merge_layers
    assert state.grid_inspection_payload_by_key is rebuilt
    assert state.grid_inspection_results_ready is True
    presenter._refresh_grid_inspection_errors_panel.assert_called_once_with(state, force_full=True)
    unified_view.update_grid_inspection_payloads.assert_called_once_with(rebuilt)
    binary_view.update_grid_inspection_payloads.assert_called_once_with(binary_layer)
    assert presenter._active_grid_pair_only is False
    assert presenter._grid_streaming_unified is None
    assert presenter._active_processing_keys == set()
    matrix_view.set_processing_keys.assert_called_with(set())


def test_cancel_with_shown_pair_reapplies_pair_view() -> None:
    """Cancel while a ones∩zeros pair is shown must keep pair findings, not merge model layers."""

    Stub = _bind("_on_grid_inspection_cancelled")
    presenter = Stub()
    state = SimpleNamespace(
        grid_inspection_payloads_by_layer={"binary": {"F_001": object()}},
        grid_inspection_payload_by_key={"F_001": object()},
        grid_inspection_results_ready=True,
        processing_state_by_key={"F_001": "running"},
        matrix_view=SimpleNamespace(set_processing_keys=MagicMock()),
    )
    pair = object()
    presenter._active_request_generation = None
    presenter._active_grid_pair_only = False
    presenter._grid_streaming_unified = None
    presenter._active_compute_state = state
    presenter._active_processing_keys = {"F_001"}
    presenter._is_active_request_generation = lambda generation: True
    presenter._show_progress_bar = MagicMock()
    presenter._shown_grid_pair = MagicMock(return_value=pair)
    presenter._apply_grid_pair_view = MagicMock()
    presenter._unified_grid_payloads_for_keys = MagicMock()
    presenter._refresh_grid_inspection_errors_panel = MagicMock()
    presenter._grid_inspection_views = lambda: {}
    presenter._sync_action_buttons = MagicMock()

    presenter._on_grid_inspection_cancelled()

    presenter._apply_grid_pair_view.assert_called_once_with(state, streaming=False)
    presenter._unified_grid_payloads_for_keys.assert_not_called()
    presenter._refresh_grid_inspection_errors_panel.assert_not_called()
    assert presenter._active_processing_keys == set()


def test_cancel_clears_payload_when_layers_empty() -> None:
    Stub = _bind("_on_grid_inspection_cancelled")
    presenter = Stub()
    state = SimpleNamespace(
        grid_inspection_payloads_by_layer={"binary": {}, "confidence": {}},
        grid_inspection_payload_by_key={"stale": object()},
        grid_inspection_results_ready=True,
        processing_state_by_key={"stale": "running"},
        matrix_view=SimpleNamespace(set_processing_keys=MagicMock()),
    )
    presenter._active_request_generation = None
    presenter._active_grid_pair_only = False
    presenter._grid_streaming_unified = None
    presenter._active_compute_state = state
    presenter._active_processing_keys = set()
    presenter._is_active_request_generation = lambda generation: True
    presenter._show_progress_bar = MagicMock()
    presenter._shown_grid_pair = MagicMock(return_value=None)
    presenter._grid_inspection_layer_keys = lambda: ("binary", "confidence")
    presenter._unified_grid_payloads_for_keys = MagicMock()
    presenter._refresh_grid_inspection_errors_panel = MagicMock()
    presenter._grid_inspection_views = lambda: {}
    presenter._sync_action_buttons = MagicMock()

    presenter._on_grid_inspection_cancelled()

    assert state.grid_inspection_payload_by_key == {}
    assert state.grid_inspection_results_ready is False
    presenter._unified_grid_payloads_for_keys.assert_not_called()
    presenter._refresh_grid_inspection_errors_panel.assert_not_called()


def test_error_list_filter_drops_conductor_zone_and_resets_stale_value() -> None:
    """List filter omits conductor_zone; stale key falls back to All (no full main window)."""

    app = QApplication.instance() or QApplication([])
    _ = app
    combo = QComboBox()
    combo.addItem("zone", "conductor_zone")
    combo.setCurrentIndex(0)
    assert combo.currentData() == "conductor_zone"

    list_filter_types = tuple(
        (label_key, error_type)
        for label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS
        if str(error_type) != "conductor_zone"
    )
    current = str(combo.currentData() or "all")
    allowed = {"all"} | {str(error_type) for _label_key, error_type in list_filter_types}
    if current not in allowed:
        current = "all"
    blocker = QSignalBlocker(combo)
    combo.clear()
    combo.addItem("All", "all")
    for _label_key, error_type in list_filter_types:
        combo.addItem(grid_inspection_error_type_icon(error_type), str(error_type), error_type)
    index = combo.findData(current)
    combo.setCurrentIndex(index if index >= 0 else 0)
    del blocker

    values = [combo.itemData(i) for i in range(combo.count())]
    assert "conductor_zone" not in values
    assert combo.currentData() == "all"
    assert "conductor_zone" in {str(v) for _k, v in GRID_INSPECTION_ERROR_TYPE_OPTIONS}

    Stub = _bind("_grid_inspection_error_filter")
    presenter = Stub()
    orphan = SimpleNamespace(currentData=MagicMock(return_value="conductor_zone"), findData=MagicMock(return_value=-1))
    presenter.grid_inspection_error_filter = orphan
    assert presenter._grid_inspection_error_filter() == "all"


def test_batch_project_persists_empty_payload_by_key() -> None:
    """«Compute and export» must not save raw binary as the error-list payload."""

    source = inspect.getsource(batch_controller.write_batch_project)
    compact = source.replace(" ", "")
    assert '"grid_inspection_payload_by_key":{}' in compact
    assert 'shown.get("binary")' not in source


def test_results_ready_false_keeps_empty_payload_by_key() -> None:
    """Mode refresh without results must not point the list at a raw layer."""

    source = inspect.getsource(KarakalPresenter._refresh_grid_inspection_mode_view)
    compact = source.replace(" ", "")
    assert "grid_inspection_payload_by_key={}" in compact
    assert "Results are not ready" in source


def test_mode_refresh_fills_payload_when_projected_but_empty() -> None:
    """Batch open with payload_by_key={} (and empty selection) must rebuild from layers."""

    source = inspect.getsource(KarakalPresenter._refresh_grid_inspection_mode_view)
    assert "payload_empty" in source
    assert "or payload_empty" in source.replace(" ", "") or "(not projected) or payload_empty" in source
    apply_source = inspect.getsource(KarakalPresenter._apply_grid_inspection_active_layer_view)
    assert "Empty matrix selection" in apply_source


def test_batch_open_empty_selection_rebuilds_list_from_layers() -> None:
    """Empty matrix selection still fills payload_by_key from stored layers."""

    Stub = _bind("_apply_grid_inspection_active_layer_view")
    presenter = Stub()
    rebuilt = {"F_001": object()}
    layers = {"binary": {"F_001": object()}}
    state = SimpleNamespace(
        grid_inspection_matrix_selection="",
        grid_inspection_payloads_by_layer=layers,
        grid_inspection_payload_by_key={},
        grid_inspection_results_ready=True,
        grid_inspection_payloads_by_model={"m1": layers},
    )
    presenter._grid_inspection_matrix_selection = lambda _state=None: ""
    presenter._unified_grid_payloads_for_keys = MagicMock(return_value=rebuilt)
    presenter._defer_live_ui = MagicMock(return_value=False)
    presenter._refresh_grid_inspection_errors_panel = MagicMock()
    presenter._shown_grid_pair = MagicMock(return_value=None)

    presenter._apply_grid_inspection_active_layer_view(state, streaming=False)

    presenter._unified_grid_payloads_for_keys.assert_called_once()
    assert state.grid_inspection_payload_by_key is rebuilt
    presenter._refresh_grid_inspection_errors_panel.assert_called_once_with(state)


def test_layer_switch_skips_panel_when_payload_ref_unchanged() -> None:
    """Layer tab click must not rebuild the error list when payload_by_key is the same object."""

    Stub = _bind("_finish_grid_inspection_layer_switch")
    presenter = Stub()
    payload = {"F_001": object()}
    widget = object()
    state = SimpleNamespace(grid_inspection_payload_by_key=payload, widget=widget)
    presenter._grid_layer_switch_generation = 3
    presenter._grid_layer_switch_payload_ref = payload
    presenter._tab_states = {widget: state}
    presenter._current_tab_state = lambda: state
    presenter._worker_thread = None
    presenter._refresh_grid_inspection_errors_panel = MagicMock()
    presenter._schedule_metric_histogram_update = MagicMock()
    presenter._show_progress_bar = MagicMock()

    presenter._finish_grid_inspection_layer_switch(state, 3)

    presenter._refresh_grid_inspection_errors_panel.assert_not_called()
    presenter._schedule_metric_histogram_update.assert_not_called()
    presenter._show_progress_bar.assert_called_once_with(visible=False)


def test_layer_switch_refreshes_when_payload_object_changed() -> None:
    """If layer change filled an empty payload map, finish must rebuild the panel."""

    Stub = _bind("_finish_grid_inspection_layer_switch")
    presenter = Stub()
    empty = {}
    filled = {"F_001": object()}
    widget = object()
    state = SimpleNamespace(grid_inspection_payload_by_key=filled, widget=widget)
    presenter._grid_layer_switch_generation = 4
    presenter._grid_layer_switch_payload_ref = empty
    presenter._tab_states = {widget: state}
    presenter._current_tab_state = lambda: state
    presenter._worker_thread = None
    presenter._refresh_grid_inspection_errors_panel = MagicMock()
    presenter._schedule_metric_histogram_update = MagicMock()
    presenter._show_progress_bar = MagicMock()

    presenter._finish_grid_inspection_layer_switch(state, 4)

    presenter._refresh_grid_inspection_errors_panel.assert_called_once_with(state)
    presenter._schedule_metric_histogram_update.assert_called_once_with(state)


def test_layer_switch_compares_payload_with_is_not_id() -> None:
    source = inspect.getsource(KarakalPresenter._on_grid_inspection_layer_changed)
    finish = inspect.getsource(KarakalPresenter._finish_grid_inspection_layer_switch)
    assert "_grid_layer_switch_payload_ref" in source
    assert "payload is not getattr" in finish.replace("  ", " ")
    assert "id(payload)" not in finish
    assert "id(getattr(state, \"grid_inspection_payload_by_key\"" not in source
