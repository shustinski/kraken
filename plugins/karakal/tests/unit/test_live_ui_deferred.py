"""Deferred live UI keeps mid-run paints off the critical path; finish still shows results."""

from __future__ import annotations

from types import SimpleNamespace

from karakal.app.presenter import KarakalPresenter
from karakal.core.performance import LiveUiMode, PerformanceConfig, load_performance_config


def test_live_ui_mode_defaults_to_deferred() -> None:
    assert PerformanceConfig().live_ui_mode is LiveUiMode.DEFERRED
    assert PerformanceConfig().defer_live_ui is True


def test_live_ui_env_override(monkeypatch) -> None:
    monkeypatch.setenv("KARAKAL_LIVE_UI", "live")
    assert load_performance_config().live_ui_mode is LiveUiMode.LIVE
    monkeypatch.setenv("KARAKAL_LIVE_UI", "off")
    assert load_performance_config().live_ui_mode is LiveUiMode.OFF
    monkeypatch.setenv("KARAKAL_LIVE_UI", "deferred")
    assert load_performance_config().live_ui_mode is LiveUiMode.DEFERRED


class _PresenterStub:
    """Bind selected KarakalPresenter methods without constructing a full QObject tree."""

    def __init__(self, mode: LiveUiMode) -> None:
        self._view = SimpleNamespace(performance_config=PerformanceConfig(live_ui_mode=mode))
        self._grid_errors_refresh_pending = False
        self._processing_visuals_state = None

    _live_ui_mode = KarakalPresenter._live_ui_mode
    _defer_live_ui = KarakalPresenter._defer_live_ui
    _schedule_grid_inspection_errors_panel_refresh = KarakalPresenter._schedule_grid_inspection_errors_panel_refresh
    _schedule_processing_visuals = KarakalPresenter._schedule_processing_visuals
    _stream_grid_inspection_active_layer_keys = KarakalPresenter._stream_grid_inspection_active_layer_keys


def test_defer_live_ui_helper() -> None:
    assert _PresenterStub(LiveUiMode.DEFERRED)._defer_live_ui() is True
    assert _PresenterStub(LiveUiMode.OFF)._defer_live_ui() is True
    assert _PresenterStub(LiveUiMode.LIVE)._defer_live_ui() is False


def test_schedule_errors_refresh_noop_when_deferred() -> None:
    presenter = _PresenterStub(LiveUiMode.DEFERRED)
    presenter._schedule_grid_inspection_errors_panel_refresh(SimpleNamespace())
    assert presenter._grid_errors_refresh_pending is False


def test_schedule_processing_visuals_noop_when_deferred() -> None:
    presenter = _PresenterStub(LiveUiMode.DEFERRED)
    presenter._schedule_processing_visuals(SimpleNamespace())
    assert presenter._processing_visuals_state is None


def test_stream_layer_keys_updates_state_without_views() -> None:
    presenter = _PresenterStub(LiveUiMode.DEFERRED)
    state = SimpleNamespace(
        grid_inspection_layer="binary",
        grid_inspection_payloads_by_model={
            "m1": {"binary": {"1": SimpleNamespace(score=0.5)}, "confidence": {}},
        },
        grid_inspection_payloads_by_layer={"binary": {}, "confidence": {}},
        grid_inspection_payload_by_key={},
        grid_inspection_results_ready=False,
    )
    calls = {"update": 0}

    class _View:
        def update_grid_inspection_payloads(self, *_args, **_kwargs):
            calls["update"] += 1

    presenter._grid_inspection_views = lambda: {"unified": _View(), "binary": _View()}
    presenter._grid_inspection_matrix_selection = lambda _state: "m1"
    presenter._grid_inspection_layer_keys = lambda: ("binary", "confidence")
    presenter._unified_grid_payloads_for_keys = lambda *_a, **_k: {"1": object()}
    presenter._current_app_mode = lambda: "grid_inspection"
    presenter._stream_grid_inspection_active_layer_keys(state, {"1"})
    assert state.grid_inspection_payloads_by_layer["binary"]["1"].score == 0.5
    assert state.grid_inspection_results_ready is True
    assert calls["update"] == 0

