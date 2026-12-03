"""Errors grouped by dirty zones: the «By dirt zones» tree, the karakal.dirt_report.v1 JSON and zone weight."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QSettings

from karakal.core.dirt_error_tree import (
    REPORT_FORMAT,
    ErrorEntry,
    FrameErrorsInput,
    build_frame_node,
    build_layer_node,
    frame_report,
    region_weight,
    zone_refs,
)
from karakal.core.dirt_export import CSV_FIELDS, csv_rows, write_frame_dirt_files
from karakal.core.dirt_regions import LEVEL_HEAVY, LEVEL_LIGHT, LEVEL_MEDIUM, DirtRegion, FrameDirtResult

from karakal.ui.dirt_error_tree_view import EMPTY_ZONE_COLOR

from test_dirt_error_link import _cell, _frame_result, _region

OLD_CSV_FIELDS = (
    "frame", "layer", "id", "level", "dirtiness", "x", "y", "w", "h",
    "parts", "area_px", "dirty_area_px", "edge", "contour",
)


def _error(index: int, bbox, *, score: float = 0.5, error_type: str = "broken_geometry", source: int = 0,
           layer: str = "a", key: str = "F_001", outline=()) -> ErrorEntry:
    return ErrorEntry(
        record_key=key, cell_index=index, error_type=error_type, status="broken", score=score, bbox=bbox,
        reasons=(error_type,), outline=outline, row=index, col=0, layer=layer, source=source,
    )


def _dirt(key: str, *regions: DirtRegion, pitch=(40.0, 60.0)) -> FrameDirtResult:
    return FrameDirtResult(key, "", "", 500, 500, False, regions=tuple(regions), settings={"pitch_px": list(pitch)})


def test_zone_weight_is_dirtiness_times_area_in_cells() -> None:
    # 0.8 x (80*60 px) / (40*60 px per cell) = 0.8 x 2 cells.
    region = _region(1, LEVEL_HEAVY, (0, 0, 80, 60))
    assert region_weight(region, (40.0, 60.0)) == 1.6
    assert zone_refs({"a": _dirt("F_001", region)})[0].weight == 1.6
    # Results without pitch in their settings use the default pitch.
    bare = FrameDirtResult("F_001", "", "", 500, 500, False, regions=(region,))
    assert zone_refs({"a": bare})[0].weight == region_weight(region)


def test_tree_assigns_errors_to_dirtiest_zone_and_keeps_outside() -> None:
    hole = ((140, 140), (200, 140), (200, 200), (140, 200))
    light = _region(1, LEVEL_LIGHT, (100, 100, 140, 140), holes=(hole,))
    heavy = _region(2, LEVEL_HEAVY, (220, 100, 80, 80))
    medium = _region(3, LEVEL_MEDIUM, (300, 300, 60, 60))
    errors = (
        _error(0, (110, 110, 10, 10), score=0.9),   # light only
        _error(1, (225, 110, 10, 10), score=0.4),   # in light and heavy -> heavy (dirtiest)
        _error(2, (150, 150, 10, 10), score=0.8),   # inside the hole of light -> outside
        _error(3, (10, 10, 10, 10), score=0.7),     # outside
        _error(4, (305, 305, 10, 10), score=0.6),   # medium
        _error(5, (310, 310, 10, 10), score=0.3),   # medium
    )
    node = build_frame_node(FrameErrorsInput("F_001", "F_001.png", errors, {"a": _dirt("F_001", light, heavy, medium)}))
    # Zones by dirtiness: heavy (0.8), medium (0.5), light (0.2); errors inside a zone by score.
    assert [zone.zone.region.id for zone in node.zones] == [2, 3, 1]
    assert [[e.cell_index for e in zone.errors] for zone in node.zones] == [[1], [4, 5], [0]]
    assert [e.cell_index for e in node.outside] == [2, 3]
    assert node.dirt_known and node.max_dirtiness == 0.8 and node.error_count == 6

    # The list's dirt tags (same zones) only save pixel tests: the assignment stays the same.
    from karakal.core.dirt_error_link import cell_dirt_level

    regions = (light, heavy, medium)
    tagged = tuple(error._replace(dirt_level=cell_dirt_level(error, regions)) for error in errors)
    hinted = build_frame_node(FrameErrorsInput("F_001", "F_001.png", tagged, {"a": _dirt("F_001", *regions)}))
    assert [[e.cell_index for e in zone.errors] for zone in hinted.zones] == [[1], [4, 5], [0]]
    assert [e.cell_index for e in hinted.outside] == [2, 3]

    # Equal dirtiness: the zone with more errors goes first.
    twin_a = _region(7, LEVEL_MEDIUM, (0, 0, 50, 50))
    twin_b = _region(8, LEVEL_MEDIUM, (100, 0, 50, 50))
    tied = build_frame_node(
        FrameErrorsInput(
            "F_002", "F_002.png",
            (_error(0, (5, 5, 5, 5), key="F_002"), _error(1, (105, 5, 5, 5), key="F_002"), _error(2, (110, 5, 5, 5), key="F_002")),
            {"a": _dirt("F_002", twin_a, twin_b)},
        )
    )
    assert [zone.zone.region.id for zone in tied.zones] == [8, 7]


def test_tree_frames_order_unknown_dirt_and_pair_zones_of_either_layer() -> None:
    dirty = FrameErrorsInput("F_1", "F_1.png", (_error(0, (10, 10, 5, 5), key="F_1"),),
                             {"a": _dirt("F_1", _region(1, LEVEL_MEDIUM, (0, 0, 50, 50)))})
    dirtier = FrameErrorsInput("F_2", "F_2.png", (_error(0, (400, 400, 5, 5), key="F_2"),),
                               {"a": _dirt("F_2", _region(1, LEVEL_HEAVY, (0, 0, 50, 50)))})
    clean = FrameErrorsInput("F_3", "F_3.png", (_error(0, (10, 10, 5, 5), key="F_3"),), {"a": _dirt("F_3")})
    unknown = FrameErrorsInput("F_4", "F_4.png", (_error(0, (10, 10, 5, 5), key="F_4"),), {"a": None})
    no_errors = FrameErrorsInput("F_5", "F_5.png", (), {"a": _dirt("F_5", _region(1, LEVEL_HEAVY, (0, 0, 50, 50)))})
    layer = build_layer_node("a", "Слой A", (clean, dirty, unknown, dirtier, no_errors))
    # By the frame's dirtiest zone (even one without errors), at equal dirt by errors; frames without
    # zones last. A frame with zones but no errors left after the filters is there too (0 errors).
    assert [frame.record_key for frame in layer.frames] == ["F_2", "F_5", "F_1", "F_3", "F_4"]
    assert layer.error_count == 4
    by_key = {frame.record_key: frame for frame in layer.frames}
    # A zone without errors stays in the tree (grey in the view), its error count 0.
    assert [len(zone.errors) for zone in by_key["F_2"].zones] == [0] and len(by_key["F_2"].outside) == 1
    assert by_key["F_5"].error_count == 0 and [len(zone.errors) for zone in by_key["F_5"].zones] == [0]
    assert by_key["F_5"].outside == ()
    assert not by_key["F_4"].dirt_known and len(by_key["F_4"].outside) == 1
    assert by_key["F_3"].dirt_known and by_key["F_3"].zones == ()
    # A frame without zones and without errors has nothing to show.
    bare = FrameErrorsInput("F_6", "F_6.png", (), {"a": _dirt("F_6")})
    assert [frame.record_key for frame in build_layer_node("a", "A", (bare,)).frames] == []

    # Empty zones keep the order of zones: by dirtiness, at equal dirtiness by errors.
    mixed = build_frame_node(
        FrameErrorsInput(
            "F_7", "F_7.png", (_error(0, (105, 5, 5, 5), key="F_7"),),
            {"a": _dirt("F_7", _region(1, LEVEL_MEDIUM, (0, 0, 50, 50)), _region(2, LEVEL_MEDIUM, (100, 0, 50, 50)),
                        _region(3, LEVEL_HEAVY, (300, 300, 50, 50)), _region(4, LEVEL_LIGHT, (200, 200, 50, 50)))},
        )
    )
    assert [(zone.zone.region.id, len(zone.errors)) for zone in mixed.zones] == [(3, 0), (2, 1), (1, 0), (4, 0)]

    # A pair finding lies in a zone of the second layer: it goes there, the zone keeps its layer.
    pair_error = _error(0, (205, 205, 10, 10), source=1, layer="pair_conflict")
    node = build_frame_node(
        FrameErrorsInput(
            "F_001", "F_001.png", (pair_error,),
            {"a": _dirt("F_001", _region(1, LEVEL_LIGHT, (50, 50, 40, 40))),
             "b": _dirt("F_001", _region(1, LEVEL_HEAVY, (200, 200, 40, 40)))},
        )
    )
    assert [(zone.zone.layer, zone.zone.region.id, len(zone.errors)) for zone in node.zones] == [("b", 1, 1), ("a", 1, 0)]

    # A layer's own error keeps to its own zones when the report says so.
    report = frame_report(
        "F_001",
        {"a": _dirt("F_001", _region(1, LEVEL_LIGHT, (50, 50, 40, 40))),
         "b": _dirt("F_001", _region(1, LEVEL_HEAVY, (200, 200, 40, 40)))},
        (_error(0, (205, 205, 10, 10), source=0), pair_error),
        {0: ("a",), 1: ("a", "b")},
    )
    zone_b = next(zone for zone in report["zones"] if zone["layer"] == "b")
    assert [e["id"] for e in zone_b["errors"]] == [pair_error.finding_id]
    assert len(report["outside"]) == 1


def test_dirt_json_schema_polygons_and_only_filtered_errors(tmp_path: Path) -> None:
    hole = ((120, 120), (140, 120), (140, 140), (120, 140))
    region = _region(1, LEVEL_HEAVY, (100, 100, 80, 80), holes=(hole,))
    partner = _region(1, LEVEL_MEDIUM, (300, 300, 40, 40))
    own = _dirt("F_001", region)
    listed = (_error(0, (105, 105, 10, 10), score=0.9), _error(2, (400, 10, 10, 10), score=0.2))
    report = frame_report("F_001", {"a": own, "b": _dirt("F_001", partner)}, listed)
    folder = tmp_path / "dirt"
    write_frame_dirt_files(own, folder, "F_001", layer="Слой A", write_view=False, report=report, report_layer="a")
    payload = json.loads((folder / "F_001.dirt.json").read_text(encoding="utf-8"))

    assert payload["report_format"] == REPORT_FORMAT == "karakal.dirt_report.v1"
    assert payload["errors_known"] is True
    assert set(payload) >= {"frame", "layer", "width", "height", "settings", "regions", "partner_regions", "outside"}
    zone = payload["regions"][0]
    assert set(zone) >= {"id", "layer", "level", "dirtiness", "peak", "weight", "bbox", "contour", "holes",
                         "area_px", "error_count", "errors"}
    assert zone["contour"] == [list(point) for point in region.contour]
    assert zone["holes"] == [[list(point) for point in hole]]
    assert zone["layer"] == "a" and zone["weight"] == region_weight(region, (40.0, 60.0))
    # Only the errors given (the list's filtered ones): one in the zone, one outside.
    assert zone["error_count"] == 1
    error = zone["errors"][0]
    assert set(error) == {"id", "type", "layer", "bbox", "score", "status", "reasons"}
    assert error["bbox"] == {"x": 105, "y": 105, "w": 10, "h": 10} and error["type"] == "broken_geometry"
    assert error["id"] == listed[0].finding_id
    assert [e["id"] for e in payload["outside"]] == [listed[1].finding_id]
    # The other layer of a pair: its zone with its polygon, apart from this layer's regions.
    assert [(z["layer"], z["id"], z["error_count"]) for z in payload["partner_regions"]] == [("b", 1, 0)]
    assert payload["partner_regions"][0]["contours"]

    # CSV: old columns unchanged and first, new ones appended.
    assert CSV_FIELDS[: len(OLD_CSV_FIELDS)] == OLD_CSV_FIELDS
    assert CSV_FIELDS[len(OLD_CSV_FIELDS):] == ("peak", "weight", "error_count")
    rows = csv_rows(own, frame="F_001", layer="Слой A", report=report, report_layer="a")
    assert rows[0]["error_count"] == 1 and rows[0]["peak"] == 0.9 and rows[0]["weight"] == zone["weight"]

    # The filters the errors went through are written beside them; none given -> null.
    assert payload["filters"] is None
    filters = {"source": "error_list", "error_types": ["small_artifact"], "hide_dirt_errors": True,
               "percentile_filters_applied": True}
    filtered = frame_report("F_001", {"a": own}, listed, filters=filters)
    write_frame_dirt_files(own, folder, "F_003", layer="Слой A", write_view=False, report=filtered, report_layer="a")
    assert json.loads((folder / "F_003.dirt.json").read_text(encoding="utf-8"))["filters"] == filters

    # No errors known (no cell check result): empty lists, no crash.
    write_frame_dirt_files(own, folder, "F_002", layer="Слой A", write_view=False)
    bare = json.loads((folder / "F_002.dirt.json").read_text(encoding="utf-8"))
    assert bare["errors_known"] is False and bare["outside"] == [] and bare["filters"] is None
    assert bare["regions"][0]["errors"] == [] and bare["regions"][0]["error_count"] == 0
    assert csv_rows(own, frame="F_002", layer="Слой A")[0]["error_count"] == ""


def test_frame_set_export_writes_errors_of_zones(tmp_path: Path) -> None:
    from karakal.core.frame_set_export import (
        ITEM_DIRT,
        FrameSetExportFrame,
        FrameSetExportModel,
        FrameSetExportPlan,
        export_frame_set,
    )

    region = _region(1, LEVEL_HEAVY, (100, 100, 80, 80))
    plan = FrameSetExportPlan(
        set_name="Выборка",
        layer_title="Нули",
        frames=(
            FrameSetExportFrame(key="F_001", name="F_001.png"),
            FrameSetExportFrame(key="F_002", name="F_002.png"),
            FrameSetExportFrame(key="F_003", name="F_003.png"),
        ),
        models=(FrameSetExportModel("zeros", "Нули"),),
        items=frozenset({ITEM_DIRT}),
        dirt_results={"zeros": {key: _dirt(key, region) for key in ("F_001", "F_002", "F_003")}},
        # F_002 has no cell check result: no errors known. F_003: left out by the list's frame filters.
        dirt_errors={"zeros": {"F_001": (_error(0, (110, 110, 10, 10), layer="zeros"),), "F_003": ()}},
        dirt_filters={"zeros": {"source": "error_list", "error_types": "all", "hide_dirt_errors": False}},
        dirt_unlisted={"zeros": frozenset({"F_003"})},
    )
    report = export_frame_set(plan, tmp_path / "out", run_name="run")
    folder = report.set_dir / "Грязь"
    first = json.loads((folder / "F_001.dirt.json").read_text(encoding="utf-8"))
    second = json.loads((folder / "F_002.dirt.json").read_text(encoding="utf-8"))
    third = json.loads((folder / "F_003.dirt.json").read_text(encoding="utf-8"))
    assert first["errors_known"] and first["regions"][0]["error_count"] == 1
    assert first["filters"] == {"source": "error_list", "error_types": "all", "hide_dirt_errors": False}
    assert first["listed"] is True
    assert not second["errors_known"] and second["regions"][0]["errors"] == [] and second["filters"] is None
    assert second["listed"] is None
    assert third["listed"] is False and third["errors_known"] and third["regions"][0]["error_count"] == 0
    with (folder / "dirt_regions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["frame"], row["error_count"]) for row in rows] == [("F_001", "1"), ("F_002", ""), ("F_003", "0")]


def test_ui_tree_follows_filters_and_opens_zone(tmp_path: Path, qtbot) -> None:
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

    c_in = _cell((110, 110, 20, 30), score=0.90, row=1, col=1)
    c_out = _cell((300, 300, 20, 30), score=0.70, row=2, col=2)
    c_small = _cell((120, 150, 10, 10), status="artifact", reasons=("small_artifact",), score=0.5, row=3, col=3)
    frame_res = _frame_result((c_in, c_out, c_small), frame_path=str(mask_path), damage_score=0.6)
    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    state.grid_inspection_payloads_by_model = {model_id: {"binary": {"F_001": frame_res}}}
    state.grid_inspection_payloads_by_layer = {"binary": {"F_001": frame_res}}
    state.grid_inspection_payload_by_key = {"F_001": frame_res}
    state.grid_inspection_results_ready = True

    # An old (dirt.v1) project: regions without the v2 contour fields still build the tree.
    zone = _region(1, LEVEL_HEAVY, (90, 90, 80, 100))
    old_zone = DirtRegion.__new__(DirtRegion)
    old_zone.__setstate__({name: getattr(zone, name) for name in DirtRegion.__slots__ if name not in {"contours", "holes"}})
    dirt_res = FrameDirtResult("F_001", str(mask_path), "", 400, 400, False, regions=(old_zone,))
    presenter._dirt_controller.import_state({"results": {model_id: {"F_001": dirt_res}}, "signature": ("dirt.v1", 37.75)})

    tree = widget.grid_inspection_error_tree
    assert widget.grid_inspection_error_list.isVisibleTo(widget) and not tree.isVisibleTo(widget)
    widget.grid_inspection_error_view_combo.setCurrentIndex(widget.grid_inspection_error_view_combo.findData("dirt_tree"))
    assert tree.isVisibleTo(widget) and not widget.grid_inspection_error_list.isVisibleTo(widget)

    def snapshot() -> list:
        presenter._refresh_grid_error_tree(state)
        out = []
        for i in range(tree.topLevelItemCount()):
            top = tree.topLevelItem(i)
            top.setExpanded(True)
            for j in range(top.childCount()):
                frame = top.child(j)
                frame.setExpanded(True)
                for k in range(frame.childCount()):
                    node = frame.child(k)
                    node.setExpanded(True)
                    # By the box: hiding rebuilds the frame result, so cell indexes may change.
                    boxes = sorted(tuple(node.child(n).data(0, 257)["bbox"])[:2] for n in range(node.childCount()))
                    out.append((node.data(0, 256), boxes))
        return out

    inside, outside, small = (110, 110), (300, 300), (120, 150)
    assert snapshot() == [("zone", [inside, small]), ("outside", [outside])]
    zone_item = tree.topLevelItem(0).child(0).child(0)
    assert "#1" in zone_item.text(0) and widget._t("dirt.level.heavy") in zone_item.text(0)

    # The error type filter narrows the tree like the list (no rerun).
    widget.grid_inspection_error_filter.setCurrentIndex(widget.grid_inspection_error_filter.findData("small_artifact"))
    assert snapshot() == [("zone", [small])]
    widget.grid_inspection_error_filter.setCurrentIndex(widget.grid_inspection_error_filter.findData("all"))

    # «Hide errors in dirt»: only the errors outside remain; the zone stays, grey, with 0 errors.
    widget.grid_inspection_hide_dirt_errors_check.setChecked(True)
    assert snapshot() == [("zone", []), ("outside", [outside])]
    assert not presenter._grid_matrix_needs_rerun(state)
    grey = tree.topLevelItem(0).child(0).child(0)
    assert grey.data(0, 256) == "zone" and grey.childCount() == 0 and not grey.data(0, 257)[1].errors
    assert grey.foreground(0).color() == EMPTY_ZONE_COLOR
    # The tree counts the same errors as the list.
    assert tree.topLevelItem(0).data(0, 257).error_count == widget.grid_inspection_error_list.count() == 1
    # A click on the grey zone opens the frame with the zone outlined.
    tree.itemClicked.emit(grey, 0)
    grey_dialog = presenter._details_dialogs[-1]
    qtbot.addWidget(grey_dialog)
    assert grey_dialog.dirt_overlay._highlight is not None and grey_dialog.dirt_overlay._highlight[0] == "F_001"
    hidden = presenter._frame_sets_controller._dirt_report_fields(state, [(model_id, "Слой")], {model_id: {"F_001": frame_res}})
    assert hidden["dirt_filters"][model_id]["hide_dirt_errors"] is True
    widget.grid_inspection_hide_dirt_errors_check.setChecked(False)
    snapshot()

    # Export of the frame set takes the list's errors (its filters) for the dirt report.
    fields = presenter._frame_sets_controller._dirt_report_fields(state, [(model_id, "Слой")], {model_id: {"F_001": frame_res}})
    exported = fields["dirt_errors"][model_id]["F_001"]
    assert sorted(tuple(error.bbox)[:2] for error in exported) == sorted([inside, outside, small])
    assert fields["dirt_zone_layers"][model_id][0] == model_id
    report = frame_report("F_001", {model_id: dirt_res}, exported, fields["dirt_source_layers"][model_id])
    assert report["zones"][0]["error_count"] == 2 and len(report["outside"]) == 1
    # Which filters chose those errors goes into the JSON of the layer.
    shown = fields["dirt_filters"][model_id]
    assert shown["source"] == "error_list" and shown["error_types"] == "all" and shown["hide_dirt_errors"] is False
    assert shown["percentile_filters_applied"] is False and shown["excluded_frames_applied"] is True
    assert {"matrix_types", "debris_min_area_px", "frame_set_applied", "pair_findings_included"} <= set(shown)
    # A frame the list leaves out is «listed»: false in the JSON; a shown one is not in the set.
    assert fields["dirt_unlisted"][model_id] == frozenset()
    state.excluded_record_keys = {"F_001"}
    dropped = presenter._frame_sets_controller._dirt_report_fields(state, [(model_id, "Слой")], {model_id: {"F_001": frame_res}})
    assert dropped["dirt_unlisted"][model_id] == frozenset({"F_001"}) and dropped["dirt_errors"][model_id]["F_001"] == ()
    state.excluded_record_keys = set()

    # Another exported layer: its rows are read once and not kept in the list's row cache.
    cache = presenter.__dict__.get("_grid_error_cells_by_result", {})
    before = dict(cache)
    other = presenter._frame_sets_controller._dirt_report_fields(
        state, [(model_id, "Слой"), ("other_layer", "Другой")], {model_id: {"F_001": frame_res}, "other_layer": {"F_001": frame_res}}
    )
    assert len(other["dirt_errors"]["other_layer"]["F_001"]) == 3
    assert presenter.__dict__.get("_grid_error_cells_by_result", {}) == before

    # The view kind goes into the project view (view.pickle) like «hide errors in dirt»; switching
    # it asks for no rerun. An old project without the key opens «By type».
    assert not presenter._grid_matrix_needs_rerun(state)
    assert presenter._project_controller._view(state)["error_view"] == "dirt_tree"
    presenter._set_grid_error_view_mode("list")
    assert widget.grid_inspection_error_list.isVisibleTo(widget) and not tree.isVisibleTo(widget)
    assert presenter._project_controller._view(state)["error_view"] == "list"
    presenter._set_grid_error_view_mode("dirt_tree")
    assert tree.isVisibleTo(widget) and presenter._grid_error_view_mode() == "dirt_tree"
    presenter._set_grid_error_view_mode(str({}.get("error_view") or "list"))
    assert presenter._grid_error_view_mode() == "list" and not presenter._grid_matrix_needs_rerun(state)
    presenter._set_grid_error_view_mode("dirt_tree")
    snapshot()

    # Click on a zone opens the frame with the zone outlined; click on an error opens it on the error.
    zone_item = tree.topLevelItem(0).child(0).child(0)
    tree.itemClicked.emit(zone_item, 0)
    dialog = presenter._details_dialogs[-1]
    qtbot.addWidget(dialog)
    assert dialog.dirt_overlay._highlight is not None and dialog.dirt_overlay._highlight[0] == "F_001"
    clicked = []
    tree.errorClicked.connect(clicked.append)
    tree.itemClicked.emit(zone_item.child(0), 0)
    assert clicked and clicked[0]["record_key"] == "F_001" and tuple(clicked[0]["bbox"])[:2] == inside
    assert len(presenter._details_dialogs) >= 2


def _tree_window(tmp_path: Path, qtbot):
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
    cells = (
        _cell((110, 110, 20, 30), score=0.90, row=1, col=1),
        _cell((300, 300, 20, 30), score=0.70, row=2, col=2),
        _cell((120, 150, 10, 10), status="artifact", reasons=("small_artifact",), score=0.5, row=3, col=3),
    )
    frame_res = _frame_result(cells, frame_path=str(mask_path), damage_score=0.6)
    state.grid_inspection_model_id = model_id
    state.grid_inspection_matrix_selection = model_id
    state.grid_inspection_payloads_by_model = {model_id: {"binary": {"F_001": frame_res}}}
    state.grid_inspection_payloads_by_layer = {"binary": {"F_001": frame_res}}
    state.grid_inspection_payload_by_key = {"F_001": frame_res}
    state.grid_inspection_results_ready = True
    dirt = presenter._dirt_controller
    dirt_res = FrameDirtResult("F_001", str(mask_path), "", 400, 400, False, regions=(_region(1, LEVEL_HEAVY, (90, 90, 80, 100)),))
    dirt.import_state({"results": {model_id: {"F_001": dirt_res}}, "signature": dirt.config().signature()})
    return widget, presenter, state


def test_ui_big_tree_is_built_in_a_thread_and_waits_for_the_run(tmp_path: Path, qtbot) -> None:
    from PyQt6.QtCore import QThread

    widget, presenter, state = _tree_window(tmp_path, qtbot)
    tree = widget.grid_inspection_error_tree
    widget.grid_inspection_error_view_combo.setCurrentIndex(widget.grid_inspection_error_view_combo.findData("dirt_tree"))

    def boxes() -> list:
        """What the tree shows now (no rebuild)."""

        out = []
        for i in range(tree.topLevelItemCount()):
            top = tree.topLevelItem(i)
            top.setExpanded(True)
            for j in range(top.childCount()):
                frame = top.child(j)
                frame.setExpanded(True)
                for k in range(frame.childCount()):
                    node = frame.child(k)
                    node.setExpanded(True)
                    out.append((node.data(0, 256), sorted(tuple(node.child(n).data(0, 257)["bbox"])[:2] for n in range(node.childCount()))))
        return out

    inside, outside, small = (110, 110), (300, 300), (120, 150)
    full = [("zone", [inside, small]), ("outside", [outside])]
    assert boxes() == full and presenter.__dict__.get("_grid_error_tree_job") is None

    shown = []
    show = presenter._show_grid_error_tree
    presenter._show_grid_error_tree = lambda layers, titles: (shown.append(layers), show(layers, titles))
    presenter.GRID_ERROR_TREE_SYNC_ROWS = -1  # every build in a thread

    def idle() -> bool:
        return presenter.__dict__.get("_grid_error_tree_job") is None

    # A filter change: the old tree stays («updating…») until the thread's tree replaces it, once.
    widget.grid_inspection_error_filter.setCurrentIndex(widget.grid_inspection_error_filter.findData("small_artifact"))
    presenter._grid_error_tree_timer.stop()
    presenter._refresh_grid_error_tree(state)
    assert not idle() and tree.note() == widget._t("dirt.tree.updating") and boxes() == full
    qtbot.waitUntil(lambda: idle() and len(shown) == 1, timeout=10000)
    assert boxes() == [("zone", [small])] and tree.note() == ""

    # A build overtaken by a new request (new run, filter) is not shown.
    presenter._refresh_grid_error_tree(state)
    presenter._reset_grid_errors_stream()
    qtbot.waitUntil(idle, timeout=10000)
    qtbot.wait(50)
    assert len(shown) == 1

    # Two requests in a row: the first is stopped, only the newest is shown.
    widget.grid_inspection_error_filter.setCurrentIndex(widget.grid_inspection_error_filter.findData("all"))
    presenter._grid_error_tree_timer.stop()
    presenter._refresh_grid_error_tree(state)
    presenter._refresh_grid_error_tree(state)
    qtbot.waitUntil(lambda: idle() and len(shown) == 2, timeout=10000)
    assert boxes() == full

    # While a run streams in the tree is not rebuilt (it says so); once after the run's end.
    fake = QThread()
    presenter._worker_thread = fake
    presenter._active_compute_state = state
    try:
        presenter._refresh_grid_error_tree(state)
        presenter._refresh_grid_inspection_errors_panel(state, force_full=True)
        qtbot.wait(1300)
        assert len(shown) == 2 and idle() and tree.note() == widget._t("dirt.tree.after_run")
    finally:
        presenter._worker_thread = None
        presenter._active_compute_state = None
    qtbot.waitUntil(lambda: idle() and len(shown) == 3, timeout=10000)
    qtbot.wait(1300)
    assert len(shown) == 3 and tree.note() == "" and boxes() == full

    # Closing the window stops a running build and waits for its thread.
    presenter._refresh_grid_error_tree(state)
    job = presenter.__dict__.get("_grid_error_tree_job")
    assert job is not None
    presenter._stop_grid_error_tree_build()
    assert idle() and not job["thread"].isRunning()
