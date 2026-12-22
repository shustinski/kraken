"""Error list, dirt tree and matrix stay on one processed payload (TEST_03250 / report §7)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from karakal.app.main_window import KarakalWidget
from karakal.app.presenter import PAIR_MARKS_LAYER
from karakal.core.domain import BuildOptions, BuildResult, FrameRecord
from karakal.core.grid_anomaly import CONTOUR_AREA_FEATURE, GridCellAnalysisResult, GridFrameAnalysisResult
from karakal.ui.ui_constants import FOLDER_CHECKED_ROLE
from test_dirt_error_link import _cell, _frame_result, _region
from karakal.core.dirt_regions import LEVEL_HEAVY, FrameDirtResult


def _widget(tmp_path: Path, qtbot) -> KarakalWidget:
    widget = KarakalWidget(settings=QSettings(str(tmp_path / "karakal.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(widget)
    return widget


def _prepare_single(tmp_path: Path, qtbot, *, frame_key: str = "F_001"):
    folder = tmp_path / "ones"
    folder.mkdir()
    mask_path = folder / f"{frame_key}.png"
    cv2.imencode(".png", np.zeros((400, 400), dtype=np.uint8))[1].tofile(str(mask_path))
    widget = _widget(tmp_path, qtbot)
    presenter = widget._presenter
    item = presenter._append_folder_item(folder, checked=True)
    item.setData(FOLDER_CHECKED_ROLE, True)
    specs = presenter._checked_model_specs()
    model_id = presenter._model_id_for_folder_item(item)
    record = FrameRecord(frame_key, f"{frame_key}.png", model_mask_paths={model_id: str(mask_path)})
    widget.app_mode_combo.setCurrentIndex(widget.app_mode_combo.findData("grid_inspection"))
    presenter._on_build_finished(BuildResult(records=(record,), options=BuildOptions(), model_specs=specs))
    state = presenter._current_tab_state()
    return widget, presenter, state, model_id, record, str(mask_path)


def _counts(presenter, state) -> tuple[int, int, int]:
    """(list rows, tree rows, matrix defect cells) for the shown payload."""

    list_rows = sum(len(rows) for _s, _k, _n, _r, rows in presenter._iter_grid_inspection_error_slots(state))
    widget = presenter._view
    previous = widget.grid_inspection_error_view_combo.currentData()
    widget.grid_inspection_error_view_combo.setCurrentIndex(
        widget.grid_inspection_error_view_combo.findData("dirt_tree")
    )
    layers, _titles = presenter._grid_error_tree_layers(state)
    tree_rows = sum(int(layer.error_count) for layer in layers)
    widget.grid_inspection_error_view_combo.setCurrentIndex(
        widget.grid_inspection_error_view_combo.findData(previous or "list")
    )
    shown = (getattr(state, "grid_inspection_payload_by_key", {}) or {}).get("F_001")
    matrix = 0
    if shown is not None:
        matrix = sum(
            1
            for cell in (getattr(shown, "per_cell_results", ()) or ())
            if str(getattr(cell, "status", "") or "") not in {"normal", "zone"}
            and "conductor_zone" not in (getattr(cell, "reasons", ()) or ())
        )
    return list_rows, tree_rows, matrix


def _assert_no_zone_in_list(presenter, state) -> None:
    for _source, _key, _name, _result, rows in presenter._iter_grid_inspection_error_slots(state):
        for row in rows:
            assert str(row[5] or "") != "zone"
            assert "conductor_zone" not in (row[6] or ())


def _debris_cell(area_px: float, bbox, *, score: float = 0.8) -> GridCellAnalysisResult:
    cell = _cell(bbox, status="broken", reasons=("small_artifact",), score=score)
    features = dict(cell.feature_snapshot or {})
    features[CONTOUR_AREA_FEATURE] = float(area_px)
    return GridCellAnalysisResult(
        row=cell.row,
        col=cell.col,
        bbox=cell.bbox,
        centroid=cell.centroid,
        contour_id=cell.contour_id,
        score=cell.score,
        status=cell.status,
        reasons=cell.reasons,
        outline=cell.outline,
        feature_snapshot=features,
    )


def test_error_list_and_tree_stable_after_show_and_mode_refresh_with_conductor_zone(tmp_path, qtbot) -> None:
    widget, presenter, state, model_id, record, mask_path = _prepare_single(tmp_path, qtbot)

    broken = _cell((110, 110, 20, 30), score=0.9, row=1, col=1)
    zone = _cell((100, 100, 40, 40), status="zone", reasons=("conductor_zone",), score=0.0, row=2, col=0)
    normal = _cell((200, 200, 20, 30), status="normal", reasons=(), score=0.0, row=3, col=3)
    outside = _cell((300, 300, 20, 30), score=0.7, row=4, col=4)
    frame_res = _frame_result((broken, zone, normal, outside), frame_path=mask_path, broken_cells=2, normal_cells=1)

    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    state.grid_inspection_payloads_by_model = {model_id: {"binary": {"F_001": frame_res}}}
    state.grid_inspection_payloads_by_layer = {"binary": {"F_001": frame_res}}
    state.grid_inspection_payload_by_key = {"F_001": frame_res}
    state.grid_inspection_results_ready = True
    state.grid_inspection_config_payload = presenter._grid_inspection_config_payload()

    region = _region(1, LEVEL_HEAVY, (90, 90, 80, 80))
    dirt_res = FrameDirtResult("F_001", mask_path, "", 400, 400, False, regions=(region,))
    presenter._dirt_controller.import_state(
        {"results": {model_id: {"F_001": dirt_res}}, "signature": presenter._dirt_controller.config().signature()}
    )

    before = _counts(presenter, state)
    _assert_no_zone_in_list(presenter, state)
    assert before[0] == before[1] == before[2]

    widget.show()
    widget.grid_inspection_content_tabs.setCurrentIndex(0)
    for _ in range(20):
        QApplication.processEvents()
    after_show = _counts(presenter, state)
    _assert_no_zone_in_list(presenter, state)
    assert after_show == before

    presenter._rebuild_unified_grid_view(state)
    presenter._refresh_grid_inspection_errors_panel(state)
    after_rebuild = _counts(presenter, state)
    _assert_no_zone_in_list(presenter, state)
    assert after_rebuild == before

    presenter._apply_grid_inspection_active_layer_view(state, streaming=False)
    after_apply = _counts(presenter, state)
    _assert_no_zone_in_list(presenter, state)
    assert after_apply == before

    widget.grid_inspection_hide_dirt_errors_check.setChecked(True)
    presenter._refresh_after_dirt_filter_change()
    hidden = _counts(presenter, state)
    _assert_no_zone_in_list(presenter, state)
    assert hidden[0] == hidden[1] == hidden[2]
    assert hidden[0] < before[0]

    widget.grid_inspection_hide_dirt_errors_check.setChecked(False)
    presenter._refresh_after_dirt_filter_change()
    restored = _counts(presenter, state)
    _assert_no_zone_in_list(presenter, state)
    assert restored == before


@pytest.mark.parametrize("live_mode", ["deferred", "live"])
@pytest.mark.parametrize("multi_model", [False, True])
def test_error_list_keeps_narrowing_after_layer_and_mode_switch(
    tmp_path, qtbot, monkeypatch, live_mode: str, multi_model: bool
) -> None:
    monkeypatch.setenv("KARAKAL_LIVE_UI", live_mode)
    folder = tmp_path / "ones"
    folder.mkdir()
    mask_path = folder / "F_001.png"
    cv2.imencode(".png", np.zeros((400, 400), dtype=np.uint8))[1].tofile(str(mask_path))
    widget = _widget(tmp_path, qtbot)
    presenter = widget._presenter
    item = presenter._append_folder_item(folder, checked=True)
    item.setData(FOLDER_CHECKED_ROLE, True)
    model_ids = [presenter._model_id_for_folder_item(item)]
    if multi_model:
        folder_b = tmp_path / "zeros"
        folder_b.mkdir()
        mask_b = folder_b / "F_001.png"
        cv2.imencode(".png", np.zeros((400, 400), dtype=np.uint8))[1].tofile(str(mask_b))
        item_b = presenter._append_folder_item(folder_b, checked=True)
        item_b.setData(FOLDER_CHECKED_ROLE, True)
        model_ids.append(presenter._model_id_for_folder_item(item_b))
    specs = presenter._checked_model_specs()
    model_id = model_ids[0]
    mask_paths = {mid: str(mask_path if mid == model_id else mask_b) for mid in model_ids}
    record = FrameRecord("F_001", "F_001.png", model_mask_paths=mask_paths)
    widget.app_mode_combo.setCurrentIndex(widget.app_mode_combo.findData("grid_inspection"))
    presenter._on_build_finished(BuildResult(records=(record,), options=BuildOptions(), model_specs=specs))
    state = presenter._current_tab_state()

    crumb = _debris_cell(12.0, (50, 50, 4, 4), score=0.5)
    kept = _debris_cell(80.0, (150, 150, 20, 20), score=0.9)
    geometry = _cell((250, 250, 20, 30), score=0.85, row=5, col=5)
    frame_res = _frame_result((crumb, kept, geometry), frame_path=str(mask_path), broken_cells=3, normal_cells=0)

    widget.grid_debris_min_area_control.set_value(24)
    widget.grid_debris_min_area_control.valueChanged.emit(24)
    state.grid_inspection_config_payload = presenter._grid_inspection_config_payload()
    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    by_model = {model_id: {"binary": {"F_001": frame_res}}}
    if multi_model:
        other = model_ids[1]
        by_model[other] = {"binary": {"F_001": frame_res}}
    state.grid_inspection_payloads_by_model = by_model
    state.grid_inspection_payloads_by_layer = {"binary": {"F_001": frame_res}}
    state.grid_inspection_results_ready = True

    if multi_model:
        presenter._apply_grid_inspection_active_layer_view(state, streaming=False)
    else:
        presenter._rebuild_unified_grid_view(state)
    presenter._refresh_grid_inspection_errors_panel(state)

    expected = _counts(presenter, state)
    assert expected[0] == expected[1] == expected[2] == 2  # crumb < 24 px dropped

    presenter._on_grid_inspection_layer_changed("binary")
    presenter._finish_grid_inspection_layer_switch(state, presenter._grid_layer_switch_generation)
    after_layer = _counts(presenter, state)
    assert after_layer == expected

    presenter._refresh_grid_inspection_mode_view()
    after_mode = _counts(presenter, state)
    assert after_mode == expected

    if live_mode == "live" and multi_model:
        presenter._active_compute_state = state
        presenter._stream_grid_inspection_active_layer_keys(state, {"F_001"})
        presenter._refresh_grid_inspection_errors_panel(state)
        assert _counts(presenter, state) == expected


def test_pair_marks_not_duplicated_after_rebuild_unified_grid_view(tmp_path, qtbot) -> None:
    widget, presenter, state, model_id, record, mask_path = _prepare_single(tmp_path, qtbot)

    defect = _cell((110, 110, 20, 30), score=0.9, row=1, col=1)
    conflict = _cell(
        (180, 180, 16, 16),
        status="broken",
        reasons=("class_conflict",),
        score=0.95,
        row=2,
        col=2,
    )
    binary = _frame_result((defect,), frame_path=mask_path, broken_cells=1, normal_cells=0)
    marks = _frame_result((conflict,), frame_path=mask_path, broken_cells=1, normal_cells=0)
    marks_by_key = {"F_001": marks}

    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    state.grid_inspection_payloads_by_model = {model_id: {"binary": {"F_001": binary}}}
    state.grid_inspection_payloads_by_layer = {
        "binary": {"F_001": binary},
        PAIR_MARKS_LAYER: dict(marks_by_key),
    }
    state.grid_inspection_payload_by_key = {"F_001": binary}
    state.grid_inspection_results_ready = True
    presenter._set_class_conflict_user_wants(True)
    # Apply rebuilds PAIR_MARKS from pair storage; keep the synthetic marks for this unit case.
    presenter._layer_conflict_marks = lambda *_args, **_kwargs: dict(marks_by_key)  # type: ignore[method-assign]

    def _conflict_sources():
        return [
            (source, row)
            for source, _key, _name, _result, rows in presenter._iter_grid_inspection_error_slots(state)
            for row in rows
            if "class_conflict" in (row[6] or ()) or str(row[7] or "") == "class_conflict"
        ]

    presenter._rebuild_unified_grid_view(state)
    presenter._refresh_grid_inspection_errors_panel(state)
    conflict_rows = _conflict_sources()
    assert len(conflict_rows) == 1
    assert conflict_rows[0][0] == 1

    presenter._apply_grid_inspection_active_layer_view(state, streaming=False)
    presenter._refresh_grid_inspection_errors_panel(state)
    conflict_rows = _conflict_sources()
    assert len(conflict_rows) == 1
    assert conflict_rows[0][0] == 1


def test_details_dialog_keeps_normal_and_conductor_zone_after_unified_rebuild(tmp_path, qtbot) -> None:
    widget, presenter, state, model_id, record, mask_path = _prepare_single(tmp_path, qtbot)

    broken = _cell((110, 110, 20, 30), score=0.9, row=1, col=1)
    zone = _cell((100, 100, 40, 40), status="zone", reasons=("conductor_zone",), score=0.0, row=2, col=0)
    normal = _cell((200, 200, 20, 30), status="normal", reasons=(), score=0.0, row=3, col=3)
    frame_res = _frame_result((broken, zone, normal), frame_path=mask_path, broken_cells=1, normal_cells=1)

    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    state.grid_inspection_payloads_by_model = {model_id: {"binary": {"F_001": frame_res}}}
    state.grid_inspection_payloads_by_layer = {"binary": {"F_001": frame_res}}
    state.grid_inspection_payload_by_key = {"F_001": frame_res}
    state.grid_inspection_results_ready = True
    state.grid_inspection_config_payload = presenter._grid_inspection_config_payload()
    state.grid_inspection_algorithm_version = __import__(
        "karakal.core.grid_anomaly", fromlist=["GRID_DAMAGE_ALGORITHM_VERSION"]
    ).GRID_DAMAGE_ALGORITHM_VERSION
    state.grid_inspection_markup_signature = presenter._grid_markup_signature()

    # Enable conductor zone visibility in the frame window checkboxes when present.
    checks = getattr(widget, "grid_error_type_checks", {}) or {}
    zone_check = checks.get("conductor_zone")
    if zone_check is not None:
        zone_check.setChecked(True)

    presenter._rebuild_unified_grid_view(state)
    reused = presenter._reusable_grid_matrix_result(state, record)
    assert reused is not None
    statuses = {str(getattr(cell, "status", "")) for cell in reused.per_cell_results}
    assert "normal" in statuses
    assert "zone" in statuses

    presenter._open_record_details(record, state)
    dialog = presenter._details_dialogs[-1]
    qtbot.addWidget(dialog)
    result = dialog._grid_inspection_result
    assert result is not None
    result_statuses = {str(getattr(cell, "status", "")) for cell in result.per_cell_results}
    assert "normal" in result_statuses
    assert "zone" in result_statuses
    marked = list(getattr(dialog, "_grid_marked_cells", ()) or ())
    assert all(str(getattr(cell, "status", "")) != "zone" for cell in marked)
    assert all("conductor_zone" not in (getattr(cell, "reasons", ()) or ()) for cell in marked)


# Правки цикла 1 (cancel / filter / batch {} / layer-id skip) — лёгкие тесты без KarakalWidget:
# plugins/karakal/tests/unit/test_grid_error_list_review_cycle1.py
# Полный Qt-сценарий cancel + consistency с виджетом здесь не гоняем при ~800–900 МБ free RAM.
