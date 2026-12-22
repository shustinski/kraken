"""Linking cell and pair errors to dirty regions: tagging, hiding, and project compatibility."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QSettings

from karakal.core import dirt_error_link as dirt_error_link_mod
from karakal.core.dirt_error_link import (
    begin_cell_dirt_level_cache,
    cell_dirt_level,
    combine_dirt_regions,
    end_cell_dirt_level_cache,
    filter_frame_result_by_dirt,
    frame_cell_dirt_levels,
)
from karakal.core.dirt_regions import (
    DIRT_VERSION,
    LEVEL_HEAVY,
    LEVEL_LIGHT,
    LEVEL_MEDIUM,
    DirtConfig,
    DirtRegion,
    FrameDirtResult,
)
from karakal.core.grid_anomaly import GridCellAnalysisResult, GridFrameAnalysisResult


def _region(
    rid: int,
    level: str,
    bbox: tuple[int, int, int, int],
    *,
    contour: tuple[tuple[int, int], ...] | None = None,
    holes: tuple[tuple[tuple[int, int], ...], ...] = (),
) -> DirtRegion:
    x, y, w, h = bbox
    ring = contour if contour is not None else ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    return DirtRegion(
        id=rid,
        level=level,
        dirtiness=0.2 if level == LEVEL_LIGHT else (0.5 if level == LEVEL_MEDIUM else 0.8),
        peak=0.9,
        bbox=bbox,
        contour=ring,
        parts=1,
        area_px=w * h,
        dirty_area_px=w * h,
        edge=False,
        contours=(ring,),
        holes=holes,
    )


def _cell(
    bbox: tuple[int, int, int, int],
    *,
    status: str = "broken",
    reasons: tuple[str, ...] = ("broken_geometry",),
    score: float = 0.75,
    outline: tuple[tuple[int, int], ...] = (),
    row: int = 1,
    col: int = 1,
) -> GridCellAnalysisResult:
    x, y, w, h = bbox
    return GridCellAnalysisResult(
        row=row,
        col=col,
        bbox=bbox,
        centroid=(x + w / 2.0, y + h / 2.0),
        contour_id=1,
        score=score,
        status=status,
        reasons=reasons,
        outline=outline,
        feature_snapshot={"width_ratio": 1.0, "height_ratio": 1.0, "area_ratio": 1.0, "solidity": 0.9},
    )


def test_cell_dirt_level_cache_rejects_stale_entry_with_recycled_regions_id() -> None:
    """Cache must not return another regions tuple's level when only numeric ids collide.

    Does not rely on the allocator reusing an address: plants a colliding key with a
    different retained regions object, which is what a recycled id would look like.
    """

    cell = _cell((0, 0, 8, 8))
    inside = _region(1, LEVEL_HEAVY, (0, 0, 8, 8))
    outside = _region(2, LEVEL_HEAVY, (100, 100, 8, 8))
    begin_cell_dirt_level_cache()
    try:
        regions_hit = (inside,)
        assert cell_dirt_level(cell, regions_hit) == LEVEL_HEAVY
        regions_miss = (outside,)
        assert cell_dirt_level(cell, regions_miss) == ""
        cache = dirt_error_link_mod._cell_dirt_level_cache
        assert cache is not None
        # Simulate a freed temporary tuple whose id was reused by regions_miss.
        colliding_key = (id(cell), id(regions_miss))
        cache[colliding_key] = (cell, regions_hit, LEVEL_HEAVY)
        assert cell_dirt_level(cell, regions_miss) == ""
        # Genuine same-object hits still reuse the stored level.
        assert cell_dirt_level(cell, regions_hit) == LEVEL_HEAVY
        assert cell_dirt_level(cell, regions_miss) == ""
    finally:
        end_cell_dirt_level_cache()
        assert dirt_error_link_mod._cell_dirt_level_cache is None


def test_cell_dirt_level_picks_strongest_and_respects_holes_and_outline() -> None:
    hole = ((140, 140), (200, 140), (200, 200), (140, 200))
    light = _region(1, LEVEL_LIGHT, (100, 100, 140, 140), holes=(hole,))
    heavy = _region(2, LEVEL_HEAVY, (190, 100, 80, 80))

    # Overlaps both light and heavy -> strongest (heavy).
    both = _cell((195, 110, 20, 20))
    assert cell_dirt_level(both, (light, heavy)) == LEVEL_HEAVY

    # Sits strictly inside the hole of light -> not in dirt.
    in_hole = _cell((155, 155, 20, 20))
    assert cell_dirt_level(in_hole, (light, heavy)) == ""

    # Outside all regions -> not in dirt.
    outside = _cell((10, 10, 20, 20))
    assert cell_dirt_level(outside, (light, heavy)) == ""

    # Outline misses the region even though its bbox overlaps the region's corner.
    tri_miss = _cell(
        (90, 90, 30, 30),
        outline=((90, 90), (118, 90), (90, 118)),  # diagonal misses (100..120, 100..120) except corner?
    )
    # Use a triangle strictly above y=99 so bbox overlaps [100..110, 100..110] only in the empty corner.
    tri_miss = _cell(
        (90, 90, 20, 20),
        outline=((90, 90), (98, 90), (98, 98), (90, 98)),
    )
    assert cell_dirt_level(tri_miss, (light,)) == ""

    # Without outline, bbox is used -> overlaps light.
    no_outline = _cell((90, 90, 20, 20), outline=())
    assert cell_dirt_level(no_outline, (light,)) == LEVEL_LIGHT


def _frame_result(
    cells: tuple[GridCellAnalysisResult, ...],
    *,
    frame_id: str = "F_001",
    frame_path: str = "",
    broken_cells: int | None = None,
    normal_cells: int | None = None,
    damage_score: float = 0.5,
) -> GridFrameAnalysisResult:
    broken = sum(1 for c in cells if c.status != "normal") if broken_cells is None else broken_cells
    normal = sum(1 for c in cells if c.status == "normal") if normal_cells is None else normal_cells
    return GridFrameAnalysisResult(
        frame_id=frame_id,
        frame_path=frame_path,
        image_width=400,
        image_height=400,
        grid_rows=6,
        grid_cols=10,
        detected_cells=len(cells),
        total_expected_cells=len(cells),
        normal_cells=normal,
        suspicious_cells=0,
        broken_cells=broken,
        missing_cells=0,
        artifact_cells=0,
        damage_score=damage_score,
        severity_level="critical" if broken else "normal",
        per_cell_results=cells,
    )


def test_tagging_does_not_change_error_class_or_score_and_filter_hides() -> None:
    medium = _region(1, LEVEL_MEDIUM, (100, 100, 80, 80))
    c_in = _cell((110, 110, 20, 30), status="broken", reasons=("broken_geometry",), score=0.82, row=1, col=1)
    c_out = _cell((300, 300, 20, 30), status="broken", reasons=("broken_geometry",), score=0.64, row=2, col=2)
    c_ok = _cell((120, 120, 20, 30), status="normal", reasons=(), score=0.0, row=1, col=2)
    frame = _frame_result((c_in, c_out, c_ok), broken_cells=2, normal_cells=1, damage_score=0.5)

    levels = frame_cell_dirt_levels(frame, (medium,))
    assert levels == {0: LEVEL_MEDIUM}
    # Original cell class, reasons and score remain untouched.
    assert c_in.status == "broken" and c_in.reasons == ("broken_geometry",) and c_in.score == 0.82

    # Without hiding -> returns exact same result.
    assert filter_frame_result_by_dirt(frame, (medium,), hide_in_dirt=False) is frame

    # With hiding -> error in dirt is reverted to normal, outside error stays, damage drops.
    hidden = filter_frame_result_by_dirt(frame, (medium,), hide_in_dirt=True)
    assert hidden is not None and hidden is not frame
    assert hidden.broken_cells == 1 and hidden.normal_cells == 2
    assert hidden.per_cell_results[0].status == "normal"
    assert hidden.per_cell_results[1].status == "broken"

    # Pair findings (class_conflict / network_only) use union of both layers and drop cleanly when hidden.
    r_a = FrameDirtResult("F_001", "", "", 500, 500, False, regions=(_region(1, LEVEL_LIGHT, (50, 50, 40, 40)),))
    r_b = FrameDirtResult("F_001", "", "", 500, 500, False, regions=(_region(1, LEVEL_HEAVY, (200, 200, 40, 40)),))
    union = combine_dirt_regions(r_a, r_b)
    pair_cell_a = _cell((55, 55, 15, 15), status="broken", reasons=("class_conflict",), score=0.9)
    pair_cell_b = _cell((205, 205, 15, 15), status="broken", reasons=("network_only",), score=0.8)
    pair_frame = _frame_result((pair_cell_a, pair_cell_b), broken_cells=2, normal_cells=0)
    assert frame_cell_dirt_levels(pair_frame, union) == {0: LEVEL_LIGHT, 1: LEVEL_HEAVY}
    hidden_pair = filter_frame_result_by_dirt(pair_frame, union, hide_in_dirt=True)
    assert hidden_pair is not None and hidden_pair.broken_cells == 0 and hidden_pair.per_cell_results == ()


def test_ui_error_list_hover_filter_and_old_project_compatibility(tmp_path: Path, qtbot) -> None:
    from karakal.app.main_window import KarakalWidget
    from karakal.core.domain import BuildOptions, BuildResult, FrameRecord
    from karakal.ui.ui_constants import FOLDER_CHECKED_ROLE

    folder = tmp_path / "ones"
    folder.mkdir()
    img = np.zeros((400, 400), dtype=np.uint8)
    mask_path = folder / "F_001.png"
    cv2.imencode(".png", img)[1].tofile(str(mask_path))

    widget = KarakalWidget(settings=QSettings(str(tmp_path / "karakal.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(widget)
    presenter = widget._presenter
    item = presenter._append_folder_item(folder, checked=True)
    item.setData(FOLDER_CHECKED_ROLE, True)
    specs = presenter._checked_model_specs()
    model_id = presenter._model_id_for_folder_item(item)
    record = FrameRecord("F_001", "F_001.png", model_mask_paths={model_id: str(mask_path)})
    widget.app_mode_combo.setCurrentIndex(widget.app_mode_combo.findData("grid_inspection"))
    presenter._on_build_finished(BuildResult(records=(record,), options=BuildOptions(), model_specs=specs))
    state = presenter._current_tab_state()

    c_in = _cell((110, 110, 20, 30), status="broken", reasons=("broken_geometry",), score=0.90, row=1, col=1)
    c_out = _cell((300, 300, 20, 30), status="broken", reasons=("broken_geometry",), score=0.70, row=2, col=2)
    frame_res = _frame_result((c_in, c_out), frame_path=str(mask_path), broken_cells=2, normal_cells=0, damage_score=0.6)
    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    state.grid_inspection_payloads_by_model = {model_id: {"binary": {"F_001": frame_res}}}
    state.grid_inspection_payloads_by_layer = {"binary": {"F_001": frame_res}}
    state.grid_inspection_payload_by_key = {"F_001": frame_res}
    state.grid_inspection_results_ready = True

    # Before dirt is computed: both errors shown, no dirt tag, nothing breaks.
    presenter._refresh_grid_inspection_errors_panel(state, force_full=True)
    assert widget.grid_inspection_error_list.count() == 2
    assert widget._t("dirt.error_in_dirt", level=widget._t("dirt.level.heavy")) not in widget.grid_inspection_error_list.item(0).text()

    # Load v1 dirt state: old regions shown + outdated version warning (no auto-recompute).
    dirt = presenter._dirt_controller
    dirt_res = FrameDirtResult("F_001", str(mask_path), "", 400, 400, False, regions=(_region(1, LEVEL_HEAVY, (90, 90, 80, 80)),))
    dirt.import_state({"results": {model_id: {"F_001": dirt_res}}, "signature": ("dirt.v1", 37.75)})
    assert dirt.is_outdated_version()
    assert widget.dirt_controls.status.text() == widget._t("dirt.outdated_version")

    # Error list shows both errors by default, with the dirt tag on the overlapping error.
    assert widget.grid_inspection_error_list.count() == 2
    texts = [widget.grid_inspection_error_list.item(i).text() for i in range(2)]
    expected_tag = widget._t("dirt.error_in_dirt", level=widget._t("dirt.level.heavy"))
    assert any(expected_tag in t for t in texts)
    assert any(expected_tag not in t for t in texts)

    # Toggle «Hide errors in dirt»: hides from error list and matrix without needing rerun.
    widget.grid_inspection_hide_dirt_errors_check.setChecked(True)
    assert widget.grid_inspection_error_list.count() == 1
    assert expected_tag not in widget.grid_inspection_error_list.item(0).text()
    assert state.grid_inspection_payload_by_key["F_001"].broken_cells == 1
    assert not presenter._grid_matrix_needs_rerun(state)

    # Frame window hover text includes dirt tag when shown, and hides mark when checkbox is on.
    presenter._open_record_details(record, state)
    dialog = presenter._details_dialogs[-1]
    qtbot.addWidget(dialog)
    assert not dialog._grid_cell_error_type_visible(c_in)
    assert dialog._grid_cell_error_type_visible(c_out)
    assert expected_tag in dialog._grid_mark_hover_text(c_in)
    assert expected_tag not in dialog._grid_mark_hover_text(c_out)

    # Uncheck restores both errors.
    widget.grid_inspection_hide_dirt_errors_check.setChecked(False)
    assert widget.grid_inspection_error_list.count() == 2
    assert state.grid_inspection_payload_by_key["F_001"].broken_cells == 2
    assert dialog._grid_cell_error_type_visible(c_in)

    # Project save/load preserves hide_dirt_errors; missing key in old project defaults to False.
    widget.grid_inspection_hide_dirt_errors_check.setChecked(True)
    view_payload = presenter._project_controller._view(state)
    assert view_payload["hide_dirt_errors"] is True
    presenter._set_hide_dirt_errors(bool({}.get("hide_dirt_errors", False)))
    assert not presenter._hide_dirt_errors_enabled()
    assert DIRT_VERSION == "dirt.v2"


def test_conductor_zone_cells_are_never_in_dirt_in_list_tree_matrix_and_window(tmp_path: Path, qtbot) -> None:
    from karakal.app.main_window import KarakalWidget
    from karakal.core.domain import BuildOptions, BuildResult, FrameRecord
    from karakal.ui.ui_constants import FOLDER_CHECKED_ROLE

    folder = tmp_path / "ones"
    folder.mkdir()
    mask_path = folder / "F_001.png"
    cv2.imencode(".png", np.zeros((400, 400), dtype=np.uint8))[1].tofile(str(mask_path))
    widget = KarakalWidget(settings=QSettings(str(tmp_path / "karakal.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(widget)
    presenter = widget._presenter
    item = presenter._append_folder_item(folder, checked=True)
    item.setData(FOLDER_CHECKED_ROLE, True)
    specs = presenter._checked_model_specs()
    model_id = presenter._model_id_for_folder_item(item)
    record = FrameRecord("F_001", "F_001.png", model_mask_paths={model_id: str(mask_path)})
    widget.app_mode_combo.setCurrentIndex(widget.app_mode_combo.findData("grid_inspection"))
    presenter._on_build_finished(BuildResult(records=(record,), options=BuildOptions(), model_specs=specs))
    state = presenter._current_tab_state()

    # In the dirty zone: a broken cell and a conductor zone record; outside: a broken cell.
    c_in = _cell((110, 110, 20, 30), score=0.9, row=1, col=1)
    zone = _cell((100, 100, 40, 40), status="zone", reasons=("conductor_zone",), score=0.0, row=2, col=0)
    c_out = _cell((300, 300, 20, 30), score=0.7, row=3, col=3)
    frame_res = _frame_result((c_in, zone, c_out), frame_path=str(mask_path))
    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    state.grid_inspection_payloads_by_model = {model_id: {"binary": {"F_001": frame_res}}}
    state.grid_inspection_payloads_by_layer = {"binary": {"F_001": frame_res}}
    state.grid_inspection_payload_by_key = {"F_001": frame_res}
    state.grid_inspection_results_ready = True
    dirt = presenter._dirt_controller
    region = _region(1, LEVEL_HEAVY, (90, 90, 80, 80))
    dirt_res = FrameDirtResult("F_001", str(mask_path), "", 400, 400, False, regions=(region,))
    dirt.import_state({"results": {model_id: {"F_001": dirt_res}}, "signature": dirt.config().signature()})

    # Zones are not defects: the list never includes the conductor zone record.
    rows = presenter._grid_error_cells(frame_res, None, dirt_regions=(region,), keep=False)
    assert {row[0]: row[10] for row in rows} == {0: LEVEL_HEAVY, 2: ""}
    assert all("conductor_zone" not in (row[6] or ()) for row in rows)

    # «Hide errors in dirt»: the list drops the broken cell in dirt; the zone stays only in the
    # frame window / filter_frame_result_by_dirt, not in the error list.
    widget.grid_inspection_hide_dirt_errors_check.setChecked(True)
    filtered = filter_frame_result_by_dirt(frame_res, (region,), hide_in_dirt=True)
    kept_including_zone = sorted(tuple(cell.bbox) for cell in filtered.per_cell_results if cell.status != "normal")
    assert kept_including_zone == [(100, 100, 40, 40), (300, 300, 20, 30)]
    rows = presenter._grid_error_cells(frame_res, None, dirt_regions=(region,), keep=False)
    assert sorted(tuple(row[3]) for row in rows) == [(300, 300, 20, 30)]

    # Rebuild so the list/tree/matrix share the processed payload (zones already out).
    presenter._rebuild_unified_grid_view(state)
    presenter._refresh_grid_inspection_errors_panel(state)
    shown = state.grid_inspection_payload_by_key["F_001"]
    matrix = [cell for cell in shown.per_cell_results if cell.status not in {"normal", "zone"}]
    widget.grid_inspection_error_view_combo.setCurrentIndex(widget.grid_inspection_error_view_combo.findData("dirt_tree"))
    layers, _titles = presenter._grid_error_tree_layers(state)
    assert widget.grid_inspection_error_list.count() == len(matrix) == sum(layer.error_count for layer in layers) == 1
    assert all(cell.status != "zone" for cell in shown.per_cell_results)

    # Frame window: the conductor zone stays in the reusable binary result (not dirt) and is not
    # treated as a list defect. Open the dialog only for dirt-level helpers on the cell objects.
    from karakal.core.grid_anomaly import GRID_DAMAGE_ALGORITHM_VERSION

    state.grid_inspection_config_payload = presenter._grid_inspection_config_payload()
    state.grid_inspection_algorithm_version = GRID_DAMAGE_ALGORITHM_VERSION
    state.grid_inspection_markup_signature = presenter._grid_markup_signature()
    reused = presenter._reusable_grid_matrix_result(state, record)
    assert reused is not None
    assert any(str(getattr(cell, "status", "")) == "zone" for cell in reused.per_cell_results)
    assert all(
        str(getattr(cell, "status", "")) != "zone"
        for cell in state.grid_inspection_payload_by_key["F_001"].per_cell_results
    )
    presenter._open_record_details(record, state)
    dialog = presenter._details_dialogs[-1]
    qtbot.addWidget(dialog)
    assert dialog._grid_cell_dirt_level(zone) == "" and dialog._grid_cell_dirt_level(c_in) == LEVEL_HEAVY
    assert not dialog._grid_cell_error_type_visible(c_in)
