"""Matrix fill by dirt peak (display-only heatmap switch)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication

from karakal.app.dirt_controller import DirtController
from karakal.core.dirt_regions import DirtRegion, FrameDirtResult
from karakal.ui.matrix_view import MatrixListWidget
from karakal.ui.ui_constants import GRID_MATRIX_FILL_DIRT, GRID_MATRIX_FILL_ERRORS


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _region(*, peak: float, dirtiness: float | None = None, level: str = "light") -> DirtRegion:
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


def _frame(*regions: DirtRegion) -> FrameDirtResult:
    return FrameDirtResult(
        frame_id="f",
        mask_path="",
        confidence_path="",
        width=100,
        height=100,
        used_confidence=False,
        regions=tuple(regions),
    )


def test_frame_dirt_peaks_uses_max_peak_across_active_layers(qapp) -> None:
    presenter = SimpleNamespace(
        _current_tab_state=lambda: None,
        _shown_grid_pair=lambda _state: None,
        _matrix_layer_model_id=lambda _state: "m1",
        _grid_inspection_model_id_for_state=lambda _state: "m1",
        _grid_conflict_pairs=lambda: (),
        _grid_inspection_views=lambda: {},
        _presenter=None,
    )
    controls = SimpleNamespace(
        runRequested=SimpleNamespace(connect=lambda *_a, **_k: None),
        cancelRequested=SimpleNamespace(connect=lambda *_a, **_k: None),
        settingsChanged=SimpleNamespace(connect=lambda *_a, **_k: None),
        filterChanged=SimpleNamespace(connect=lambda *_a, **_k: None),
        set_status=lambda *_a, **_k: None,
        set_frames=lambda *_a, **_k: None,
        filter_on=lambda: False,
    )
    # Bypass QObject signal wiring: build a bare controller shell.
    dirt = DirtController.__new__(DirtController)
    dirt._presenter = presenter
    dirt._controls = controls
    dirt._results = {
        "m1": {
            "heavy": _frame(_region(peak=0.9, dirtiness=0.4, level="heavy")),
            "light": _frame(_region(peak=0.2, dirtiness=0.9, level="light")),
            "clean": _frame(),
        }
    }
    dirt._result_signature = ()
    presenter._dirt_controller = dirt

    peaks = dirt.frame_dirt_peaks()
    assert peaks["heavy"] == pytest.approx(0.9)
    assert peaks["light"] == pytest.approx(0.2)
    assert peaks["clean"] == pytest.approx(0.0)
    # Peak ranking (not dirtiness): heavy peak is worse than light even if dirtiness is lower.
    assert peaks["heavy"] > peaks["light"]


def test_fill_mode_switch_recolors_without_new_analysis(qapp) -> None:
    from karakal.core.domain import FrameRecord
    from karakal.ui.matrix_view import MatrixLayoutConfig

    view = MatrixListWidget()
    view.set_layout_config(MatrixLayoutConfig(mode="indexed_grid", frames_per_row=8, total_frames=2))
    view.set_grid_inspection_visual_mode(True, refresh=False)
    records = [FrameRecord("frame_0001", "frame_0001.png"), FrameRecord("frame_0002", "frame_0002.png")]
    view.set_records(records, sort_mode="name", reset_view=True)
    view.set_dirt_peaks({"frame_0001": 0.9, "frame_0002": 0.1})
    # Fake payloads so error mode has colours too.
    view._grid_inspection_payload_by_key = {
        "frame_0001": (None, SimpleNamespace(score=0.1)),
        "frame_0002": (None, SimpleNamespace(score=0.1)),
    }
    view._is_grid_inspection_target_record = lambda _record: True  # type: ignore[method-assign]
    view._frozen_color_window = (0.4, 0.5)
    view.set_grid_matrix_fill_mode(GRID_MATRIX_FILL_ERRORS)
    info_errors = view.color_scale_info()
    assert info_errors.metric_key == "grid_damage_quality"

    rebuilt: list[bool] = []
    real_build = view._build_overview_image

    def _track(placements):
        rebuilt.append(True)
        return real_build(placements)

    view._build_overview_image = _track  # type: ignore[method-assign]
    view.set_grid_matrix_fill_mode(GRID_MATRIX_FILL_DIRT)
    info_dirt = view.color_scale_info()
    assert info_dirt.metric_key == "grid_dirt_peak"
    assert view.grid_matrix_fill_mode() == GRID_MATRIX_FILL_DIRT
    assert view._frozen_color_window is None
    assert rebuilt, "overview must be rebuilt on fill-mode switch"
    # Same peaks → quality 0.1 vs 0.9; dirtier frame maps nearer the bad end of the palette.
    assert view.palette_position_for_quality(1.0 - 0.9) < view.palette_position_for_quality(1.0 - 0.1)
    dirty = view._background_color_for_record(records[0])
    clean = view._background_color_for_record(records[1])
    assert dirty != clean


def test_soft_dirt_peaks_full_refresh_when_window_shifts(qapp) -> None:
    from karakal.core.domain import FrameRecord
    from karakal.ui.matrix_view import MatrixLayoutConfig

    n = 20
    view = MatrixListWidget()
    view.set_layout_config(MatrixLayoutConfig(mode="indexed_grid", frames_per_row=8, total_frames=n))
    view.set_grid_inspection_visual_mode(True, refresh=False)
    records = [FrameRecord(f"frame_{i:05d}", f"frame_{i:05d}.png") for i in range(1, n + 1)]
    view.set_records(records, sort_mode="name", reset_view=True)
    view.set_grid_matrix_fill_mode(GRID_MATRIX_FILL_DIRT, refresh=False)
    view._is_grid_inspection_target_record = lambda _record: True  # type: ignore[method-assign]
    # Clustered peaks → auto window is stable against a tiny mid-range edit.
    base = {r.key: 0.30 + 0.01 * (i % 5) for i, r in enumerate(records)}
    view.set_dirt_peaks(base)
    window0 = view.color_window()

    rebuilt: list[bool] = []
    real_build = view._build_overview_image

    def _track(placements):
        rebuilt.append(True)
        return real_build(placements)

    view._build_overview_image = _track  # type: ignore[method-assign]

    soft_same = dict(base)
    soft_same[records[10].key] = 0.305
    view.set_dirt_peaks(soft_same, soft=True)
    assert view.color_window() == window0
    assert not rebuilt, "soft with stable window must not rebuild overview"

    # Extreme peak shifts the auto window → full refresh_scene.
    soft_shift = dict(soft_same)
    soft_shift[records[0].key] = 0.99
    view.set_dirt_peaks(soft_shift, soft=True)
    assert view.color_window() != window0
    assert rebuilt, "soft with shifted window must refresh_scene"


def test_dirt_fill_unknown_frame_is_neutral(qapp) -> None:
    from karakal.core.domain import FrameRecord

    view = MatrixListWidget()
    view.set_grid_inspection_visual_mode(True, refresh=False)
    view.set_dirt_peaks({"known": 0.5})
    view.set_grid_matrix_fill_mode(GRID_MATRIX_FILL_DIRT, refresh=False)
    view._update_grid_inspection_score_window()
    view._is_grid_inspection_target_record = lambda _record: True  # type: ignore[method-assign]
    known = FrameRecord("known", "known.png")
    unknown = FrameRecord("unknown", "unknown.png")
    expected_unknown = view._faded_color(view._background_color_for_grid_result(None), unknown)
    assert view._background_color_for_record(unknown).rgba() == expected_unknown.rgba()
    assert view._background_color_for_record(known) != view._background_color_for_record(unknown)


def test_dirt_mode_hides_corner_marks(qapp) -> None:
    view = MatrixListWidget()
    view.set_dirt_marks({"a": QColor(255, 0, 0)})
    view.set_grid_matrix_fill_mode(GRID_MATRIX_FILL_DIRT, refresh=False)
    # Style path: corner marker only when fill is errors.
    record = SimpleNamespace(key="a", display_name="a")
    item = SimpleNamespace(
        record=record,
        set_excluded=lambda *_a, **_k: None,
        setPen=lambda *_a, **_k: None,
        setBrush=lambda *_a, **_k: None,
        set_attention_marker=lambda kind, color: setattr(item, "marker", (kind, color)),
        grid_inspection_enabled=False,
        grid_thumbnail=None,
        grid_result=None,
        marker=None,
    )
    view._item_by_key = {"a": item}
    view._excluded_record_keys = set()
    view._highlighted_record_keys = set()
    view._processing_keys = set()
    view._range_selected_keys = set()
    view._reference_key = None
    view._selected_item = None
    view._hovered_item = None
    view._grid_inspection_visual_mode = True
    view._participating_keys = None
    view._apply_item_style(item, sync_tile_state=False)
    assert item.marker == (None, None) or item.marker[0] is None

    view.set_grid_matrix_fill_mode(GRID_MATRIX_FILL_ERRORS, refresh=False)
    view._apply_item_style(item, sync_tile_state=False)
    assert item.marker is not None and item.marker[0] == "dirt"


def test_project_view_field_includes_fill_mode() -> None:
    from karakal.app.project_controller import VIEW_FIELDS

    assert "grid_matrix_fill_mode" in VIEW_FIELDS
