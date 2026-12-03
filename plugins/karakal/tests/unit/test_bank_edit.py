"""Stage 2 of the bank of normal cells, the core: «not an error → normal», taking examples out, odd
examples and the quality of the bank, the bank in a file, the history and the quick recalculation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from karakal.core import bank_io
from karakal.core.bank_edit import (
    CODE_DEBRIS,
    CODE_HOLE,
    CODE_MERGE,
    CODE_PAIR,
    CODE_SPARSE,
    CODE_SPLIT,
    CODE_UNKNOWN,
    CODE_ZONE,
    NORM_BLOCK,
    NORM_OK,
    NORM_WARN,
    NormItem,
    REASON_ALL_REMOVED,
    apply_exclusions,
    classify_for_norm,
    examples_left,
    exemplar_key,
    plan_additions,
    present_keys,
    signature_of_keys,
)
from karakal.core.bank_history import KIND_ADD, KIND_REMOVE, BankEdit, BankHistory
from karakal.core.bank_outliers import (
    OUTLIER_SIZE_DEVIATION,
    OUTLIER_UNUSUALNESS,
    QUALITY_MAX_OUTLIER_SHARE,
    QUALITY_MAX_SIZE_SPREAD,
    QUALITY_MIN_EXAMPLES,
    WARN_FEW_EXAMPLES,
    WARN_MANY_OUTLIERS,
    WARN_NOT_READY,
    WARN_WIDE_SPREAD,
    find_outliers,
    quality_report,
)
from karakal.core.cell_components import extract_components
from karakal.core.cell_error_analysis import CellErrorConfig, analyze_cell_errors
from karakal.core.grid_anomaly import RunProfileRequest, estimate_run_normal_profile, with_bank_edits
from karakal.core.normal_bank import (
    STATUS_INSUFFICIENT,
    ManualCell,
    NormalBank,
    apply_manual_cells,
    build_normal_bank,
    exemplar_view,
    shape_descriptor,
)


def _frame(seed: int, extra: tuple[tuple[int, int, np.ndarray], ...] = ()) -> np.ndarray:
    """A lattice of cells that differ a little (width 17-19, height 38-42, a nibbled corner)."""

    rng = np.random.default_rng(seed)
    image = np.zeros((420, 420), dtype=np.uint8)
    for row in range(8):
        for col in range(8):
            width, height = 18 + int(rng.integers(-1, 2)), 40 + int(rng.integers(-2, 3))
            left, top = 10 + col * 50, 10 + row * 50
            image[top : top + height, left : left + width] = 255
            nibble = int(rng.integers(0, 3))
            if nibble:
                image[top : top + nibble, left : left + nibble] = 0
    for left, top, piece in extra:
        image[top : top + piece.shape[0], left : left + piece.shape[1]] = piece
    return image


def _bitten(corner: int = 10) -> np.ndarray:
    piece = np.full((40, 18), 255, dtype=np.uint8)
    piece[:corner, :corner][np.tri(corner, dtype=bool)[::-1]] = 0
    return piece


def _wide() -> np.ndarray:
    return np.full((40, 32), 255, dtype=np.uint8)


def _bank(frames: int = 6, start: int = 0) -> NormalBank:
    bank = build_normal_bank([extract_components(_frame(seed)) for seed in range(start, start + frames)])
    assert bank.ready
    return bank


def _manual(piece: np.ndarray, *, cell_id: str = "m1", size_normal: bool = False) -> ManualCell:
    image = np.zeros((120, 120), dtype=np.uint8)
    image[30 : 30 + piece.shape[0], 40 : 40 + piece.shape[1]] = piece
    components = extract_components(image)
    item = components.components[0]
    return ManualCell(
        cell_id=cell_id,
        view=exemplar_view(item, components.labels, "f.png"),
        descriptor=shape_descriptor(item, components.labels),
        size_normal=size_normal,
    )


def _save(folder: Path, name: str, image: np.ndarray) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    cv2.imwrite(str(path), image)
    return str(path)


# --- 1. what may be called normal ---------------------------------------------------------------------


def test_split_and_merge_are_refused_and_debris_zone_unknown_ask_first() -> None:
    assert classify_for_norm(("broken_geometry",), ("shape",)) == classify_for_norm(("broken_geometry",), ("shape",))
    assert classify_for_norm(("broken_geometry",), ("split_fragments",)).action == NORM_BLOCK
    assert classify_for_norm(("broken_geometry",), ("split_fragments",)).code == CODE_SPLIT
    assert classify_for_norm(("merged_contour",)).code == CODE_MERGE
    assert classify_for_norm(("class_conflict",)).code == CODE_PAIR
    for reasons, flags, code in (
        (("small_artifact",), ("not_cell_like",), CODE_DEBRIS),
        (("conductor_zone",), (), CODE_ZONE),
        (("broken_geometry",), ("large_irregular",), CODE_UNKNOWN),
        (("broken_geometry",), ("hole",), CODE_HOLE),
        (("sparse_cell",), (), CODE_SPARSE),
    ):
        verdict = classify_for_norm(reasons, flags)
        assert (verdict.action, verdict.code) == (NORM_WARN, code)
    shape = classify_for_norm(("broken_geometry",), ("shape",))
    assert shape.action == NORM_OK and not shape.size_normal
    # What the analysis objected to in the size becomes normal with the cell.
    assert classify_for_norm(("broken_geometry",), ("size_width", "shape")).size_normal


def test_a_selection_is_sorted_into_add_ask_and_skip() -> None:
    def item(name: str, reasons: tuple, flags: tuple = ()) -> NormItem:
        return NormItem(name, name, (0, 0, 5, 5), classify_for_norm(reasons, flags))

    plan = plan_additions(
        [
            item("a", ("broken_geometry",), ("shape",)),
            item("b", ("small_artifact",)),
            item("c", ("merged_contour",)),
            item("d", ("broken_geometry",), ("split_fragments",)),
            item("e", ("conductor_zone",)),
        ]
    )
    assert [entry.record_key for entry in plan.addable] == ["a"]
    assert [entry.record_key for entry in plan.ask] == ["b", "e"]
    assert [entry.record_key for entry in plan.blocked] == ["c", "d"]
    assert plan.total == 5


# --- 2. taking examples out -----------------------------------------------------------------------------


def test_taking_examples_out_changes_only_the_examples() -> None:
    bank = _bank()
    keys = sorted(present_keys(bank))
    assert len(keys) > 10
    gone = keys[:5]
    edited = apply_exclusions(bank, gone)
    assert edited.exemplar_count < bank.exemplar_count
    assert edited.exemplar_count == examples_left(bank, gone)
    assert not (set(gone) & present_keys(edited))
    # The usual cell, its spreads, the unit of distance, the limits: as the bank was built.
    for name in ("cell_width", "cell_height", "cell_area", "distance_norm", "shape_limit", "frames_used", "candidates"):
        assert getattr(edited, name, None) == getattr(bank, name, None), name
    assert np.array_equal(edited.normal_sizes, bank.normal_sizes)
    assert edited.bank_id != bank.bank_id
    # Nothing to take out: the very bank.
    assert apply_exclusions(bank, []) is bank
    assert apply_exclusions(bank, ["no-such-key"]) is bank


def test_taking_every_example_out_leaves_a_bank_that_is_not_ready() -> None:
    bank = _bank()
    empty = apply_exclusions(bank, present_keys(bank))
    assert not empty.ready and empty.status == STATUS_INSUFFICIENT and empty.reason == REASON_ALL_REMOVED


def test_exclusions_apply_to_drawn_examples_too() -> None:
    bank = apply_manual_cells(_bank(), [_manual(_bitten(10))])
    key = exemplar_key(bank.operator_views[-1])
    edited = apply_exclusions(bank, [key])
    assert len(edited.operator_exemplars) == len(bank.operator_exemplars) - 1
    assert edited.bank_id != bank.bank_id


def test_the_signature_of_exclusions_follows_the_set_and_is_empty_for_none() -> None:
    assert signature_of_keys([]) == ""
    assert signature_of_keys(["a", "b"]) == signature_of_keys(["b", "a", "a"]) != signature_of_keys(["a"])


# --- 3. odd examples ---------------------------------------------------------------------------------------


def test_odd_examples_are_marked_by_shape_and_by_size_and_nothing_is_removed() -> None:
    bank = _bank()
    plain = find_outliers(bank)
    assert plain.count == 0 and plain.total == bank.exemplar_count
    with_odd = apply_manual_cells(bank, [_manual(_bitten(14), cell_id="shape"), _manual(_wide(), cell_id="size")])
    marks = find_outliers(with_odd)
    shape_index, size_index = len(with_odd.operator_exemplars) - 2, len(with_odd.operator_exemplars) - 1
    assert marks.is_outlier("operator", shape_index) and "shape" in marks.reasons("operator", shape_index)
    assert marks.is_outlier("operator", size_index) and "size" in marks.reasons("operator", size_index)
    assert marks.unusual["operator"][shape_index] > OUTLIER_UNUSUALNESS
    assert marks.size_deviation["operator"][size_index] > OUTLIER_SIZE_DEVIATION
    # Only the odd ones: the cell-sized shape-only example is not odd by size.
    assert "size" not in marks.reasons("operator", shape_index)
    assert marks.count >= 2 and marks.total == with_odd.exemplar_count
    # A mark shows; it removes nothing and changes nothing in the bank.
    assert with_odd.exemplar_count == bank.exemplar_count + 2
    assert find_outliers(with_odd).count == marks.count
    assert with_odd.bank_id == apply_manual_cells(bank, [_manual(_bitten(14), cell_id="shape"), _manual(_wide(), cell_id="size")]).bank_id


# --- 4. quality ---------------------------------------------------------------------------------------------


def test_every_quality_warning_has_its_own_case() -> None:
    good = quality_report(_bank(6))
    assert good.ready and not good.warnings and good.total >= QUALITY_MIN_EXAMPLES

    assert quality_report(None).has(WARN_NOT_READY)
    assert quality_report(NormalBank(source="session", status=STATUS_INSUFFICIENT, reason="few_cells")).has(WARN_NOT_READY)

    full = _bank(6)
    keys = sorted(present_keys(full))
    thin = apply_exclusions(full, keys[2:])
    report = quality_report(thin)
    assert thin.ready and report.has(WARN_FEW_EXAMPLES) and report.total < QUALITY_MIN_EXAMPLES

    # Half as many cells much wider as the bank has: the sizes of the examples spread far.
    base = _bank(2)
    wide = apply_manual_cells(base, [_manual(_wide(), cell_id=f"w{index}") for index in range(base.exemplar_count)])
    spread = quality_report(wide)
    assert spread.width_spread > QUALITY_MAX_SIZE_SPREAD and spread.has(WARN_WIDE_SPREAD)
    assert not quality_report(base).has(WARN_WIDE_SPREAD)

    odd = apply_manual_cells(
        _bank(2),
        [_manual(np.full((40, 26 + index % 6), 255, dtype=np.uint8), cell_id=f"odd{index}") for index in range(60)],
    )
    many = quality_report(odd)
    assert many.outlier_share > QUALITY_MAX_OUTLIER_SHARE and many.has(WARN_MANY_OUTLIERS)
    assert many.manual_count == 60 and many.drawn_count == 0


def test_a_side_that_varies_by_design_is_not_judged_by_its_spread() -> None:
    def frame(width: int) -> np.ndarray:
        image = np.zeros((420, 420), dtype=np.uint8)
        for row in range(8):
            for col in range(8):
                image[10 + row * 50 : 50 + row * 50, 10 + col * 50 : 10 + col * 50 + width] = 255
        return image

    bank = build_normal_bank([extract_components(frame(18)), extract_components(frame(21))])
    assert bank.ready and bank.width_variable
    report = quality_report(bank)
    assert report.width_spread == 0.0 and not report.has(WARN_WIDE_SPREAD)


# --- 5. the bank in a file ----------------------------------------------------------------------------------


def test_a_bank_file_gives_back_the_same_bank(tmp_path) -> None:
    bank = _bank()
    path = bank_io.save_bank_file(tmp_path / "bank", bank, layer_name="L")
    assert path.suffix == ".json" and json.loads(path.read_text(encoding="utf-8"))["schema"] == bank_io.BANK_FILE_SCHEMA
    loaded = bank_io.load_bank_file(path, bank.bank_id)
    assert loaded.bank.bank_id == bank.bank_id == loaded.bank_id and loaded.layer_name == "L"
    assert len(loaded.bank.exemplar_views) == len(bank.exemplar_views)
    assert [view.mask_bits for view in loaded.bank.exemplar_views] == [view.mask_bits for view in bank.exemplar_views]
    assert np.array_equal(loaded.bank.normal_sizes, bank.normal_sizes)
    assert (loaded.bank.cell_width, loaded.bank.cell_height, loaded.bank.cell_area) == (bank.cell_width, bank.cell_height, bank.cell_area)
    # It judges a cell as the bank itself does.
    image = _frame(99, extra=((160, 160, _bitten(10)),))
    assert analyze_cell_errors(image, loaded.bank).class_counts() == analyze_cell_errors(image, bank).class_counts()


def test_hand_added_cells_travel_in_the_file_as_examples(tmp_path) -> None:
    bank = apply_manual_cells(_bank(), [_manual(_bitten(10))])
    path = bank_io.save_bank_file(tmp_path / "with_cells.json", bank)
    loaded = bank_io.load_bank_file(path)
    assert loaded.bank.exemplar_count == bank.exemplar_count and loaded.bank.manual_ids == ()
    # They are still examples of the file's bank: the cell stops being an error.
    assert analyze_cell_errors(_frame(7, extra=((160, 160, _bitten(10)),)), loaded.bank).class_counts() == {}


def test_a_file_that_cannot_be_used_says_why_and_never_raises_anything_else(tmp_path) -> None:
    bank = _bank()
    path = bank_io.save_bank_file(tmp_path / "b.json", bank)
    with pytest.raises(bank_io.BankFileError) as missing:
        bank_io.load_bank_file(tmp_path / "gone.json")
    assert missing.value.code == bank_io.CODE_MISSING
    # The file holds another bank than the one the project stored.
    with pytest.raises(bank_io.BankFileError) as changed:
        bank_io.load_bank_file(path, "0" * 40)
    assert changed.value.code == bank_io.CODE_CHANGED
    garbage = tmp_path / "garbage.json"
    garbage.write_text("not json", encoding="utf-8")
    with pytest.raises(bank_io.BankFileError) as unreadable:
        bank_io.load_bank_file(garbage)
    assert unreadable.value.code == bank_io.CODE_UNREADABLE
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema": "something.else"}), encoding="utf-8")
    with pytest.raises(bank_io.BankFileError) as schema:
        bank_io.load_bank_file(other)
    assert schema.value.code == bank_io.CODE_SCHEMA
    # An example changed by hand in the file: the bank id no longer matches.
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["bank"]["distance_norm"] = float(payload["bank"]["distance_norm"]) + 3.0
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(bank_io.BankFileError) as damaged:
        bank_io.load_bank_file(tampered)
    assert damaged.value.code == bank_io.CODE_DAMAGED


def test_cell_sizes_are_compared_with_a_tolerance() -> None:
    bank = _bank()
    same = bank_io.compare_cells(bank, _bank(5, start=20))
    assert not bank_io.exceeds_tolerance(same) and {diff.name for diff in same} == {"cell_width", "cell_height", "cell_area"}

    def frame(width: int) -> np.ndarray:
        image = np.zeros((420, 420), dtype=np.uint8)
        for row in range(8):
            for col in range(8):
                image[10 + row * 50 : 50 + row * 50, 10 + col * 50 : 10 + col * 50 + width] = 255
        return image

    narrow = build_normal_bank([extract_components(frame(14)), extract_components(frame(14))])
    diffs = bank_io.compare_cells(bank, narrow)
    assert bank_io.exceeds_tolerance(diffs)
    width = next(diff for diff in diffs if diff.name == "cell_width")
    assert width.exceeds and width.percent == pytest.approx(100 * abs(narrow.cell_width - bank.cell_width) / bank.cell_width)
    assert bank_io.compare_cells(None, bank) == []


# --- a bank from a file, taken-out examples and the disk cache of banks -------------------------------------


def test_edits_are_put_over_what_the_cache_gives_so_an_old_bank_never_comes_back(tmp_path) -> None:
    from karakal.core import grid_anomaly

    paths = tuple(_save(tmp_path / "run", f"F_{seed}.png", _frame(seed)) for seed in range(4))
    plain = RunProfileRequest(paths).resolve()
    assert plain is not None and plain.normal_bank.ready
    # The bank of the masks is in the disk cache (the tests' own folder, see conftest): it is the one the
    # next requests get, whatever the operator took out or connected.
    assert list(Path(grid_anomaly.RUN_PROFILE_CACHE_DIR).glob("*.pickle"))
    keys = sorted(present_keys(plain.normal_bank))[:4]
    # With examples taken out: the same masks, the cache holds the bank as the masks give it.
    cut = RunProfileRequest(paths, excluded_keys=tuple(keys)).resolve()
    assert cut.normal_bank.bank_id != plain.normal_bank.bank_id
    assert not (set(keys) & present_keys(cut.normal_bank))
    assert cut.base_bank.bank_id == plain.normal_bank.bank_id
    # And back: no exclusions give the whole bank again, not the cut one.
    again = RunProfileRequest(paths).resolve()
    assert again.normal_bank.bank_id == plain.normal_bank.bank_id
    # A bank from a file stands in for the layer's own; the hand-added cells go on top of it.
    other = _bank(5, start=30)
    manual = _manual(_bitten(10))
    attached = RunProfileRequest(paths, manual_cells=(manual,), attached_bank=other).resolve()
    assert attached.normal_bank.bank_id == apply_manual_cells(other, [manual]).bank_id != plain.normal_bank.bank_id
    assert attached.base_bank.bank_id == other.bank_id
    assert RunProfileRequest(paths, manual_cells=(manual,)).resolve().normal_bank.bank_id != attached.normal_bank.bank_id
    # With every edit: the order is file/base, exclusions, hand-added cells.
    edited = with_bank_edits(plain, (manual,), keys)
    assert edited.normal_bank.manual_ids == ("m1",) and not (set(keys) & present_keys(edited.normal_bank))
    assert edited.base_bank.bank_id == plain.normal_bank.bank_id


def test_a_profile_with_edits_keeps_the_bank_before_them(tmp_path) -> None:
    paths = [_save(tmp_path / "run", f"F_{seed}.png", _frame(seed)) for seed in range(3)]
    plain = estimate_run_normal_profile(paths)
    keys = sorted(present_keys(plain.normal_bank))[:3]
    cut = with_bank_edits(plain, (), keys)
    assert cut.base_bank.bank_id == plain.normal_bank.bank_id
    # The edits are taken back by listing none of them: the bank as the masks gave it.
    assert with_bank_edits(cut, (), ()).normal_bank.bank_id == plain.normal_bank.bank_id


def test_every_cache_of_results_is_keyed_by_the_bank_so_an_edit_gives_new_keys(tmp_path) -> None:
    from karakal.core import pair_agreement, pair_conflict

    paths = [_save(tmp_path / "run", f"F_{seed}.png", _frame(seed)) for seed in range(3)]
    plain = estimate_run_normal_profile(paths)
    cut = with_bank_edits(plain, (), sorted(present_keys(plain.normal_bank))[:3])
    attached = with_bank_edits(plain, (), (), _bank(5, start=30), frame_id="file:x")
    first, second = Path(paths[0]), Path(paths[1])
    for other in (cut, attached):
        assert other.normal_bank.bank_id != plain.normal_bank.bank_id
        assert other.cache_payload() != plain.cache_payload()  # the cache of a layer's frames
        assert pair_conflict._cache_key(first, second, "f", plain.normal_bank, plain.normal_bank) != pair_conflict._cache_key(
            first, second, "f", other.normal_bank, plain.normal_bank
        )
        assert pair_agreement._cache_key(
            first, second, "f", plain.normal_bank, plain.normal_bank, CellErrorConfig()
        ) != pair_agreement._cache_key(first, second, "f", plain.normal_bank, other.normal_bank, CellErrorConfig())
    # Taking the edits back gives the old keys: the old results are valid again.
    again = with_bank_edits(cut, (), ())
    assert again.normal_bank.bank_id == plain.normal_bank.bank_id
    assert again.seed_count == plain.seed_count == plain.normal_bank.exemplar_count
    drop = {"shape_template": None}
    assert {**again.cache_payload(), **drop} == {**plain.cache_payload(), **drop}


def test_exclusions_log_when_not_applied_and_signature_counts_only_present_keys(caplog) -> None:
    import logging
    from dataclasses import replace

    bank = _bank(4)
    present = sorted(present_keys(bank))
    assert signature_of_keys(["missing_1", "missing_2"], bank) == ""
    assert signature_of_keys([present[0], "missing_1"], bank) == signature_of_keys([present[0]], bank) != ""

    # Missing keys are logged.
    with caplog.at_level(logging.WARNING, logger="karakal.core.bank_edit"):
        same = apply_exclusions(bank, ["missing_key_xyz"])
    assert same is bank
    assert any("not found" in rec.message for rec in caplog.records)

    # A bank loaded without views logs that exclusions could not be applied.
    caplog.clear()
    no_views = replace(bank, exemplar_views=())
    with caplog.at_level(logging.WARNING, logger="karakal.core.bank_edit"):
        same2 = apply_exclusions(no_views, [present[0]])
    assert same2 is no_views
    assert any("do not match exemplars" in rec.message for rec in caplog.records)


def test_attached_bank_does_not_duplicate_manual_cell_with_same_exemplar_key(tmp_path) -> None:
    bank = _bank(4)
    manual = _manual(_bitten(10), cell_id="m1")
    with_manual = apply_manual_cells(bank, [manual])
    path = bank_io.save_bank_file(tmp_path / "b.json", with_manual)
    loaded = bank_io.load_bank_file(path).bank
    # Attaching the saved bank to a layer that already holds the same manual cell does not add it twice.
    profile = with_bank_edits(None, manual_cells=(manual,), attached_bank=loaded, frame_id="file:x")
    assert profile is not None
    assert profile.normal_bank.exemplar_count == loaded.exemplar_count
    assert profile.normal_bank.bank_id == loaded.bank_id
    assert profile.seed_count == loaded.exemplar_count


def test_with_manual_cells_updates_seed_count(tmp_path) -> None:
    from karakal.core.grid_anomaly import with_manual_cells

    paths = [_save(tmp_path / "run", f"F_{seed}.png", _frame(seed)) for seed in range(3)]
    plain = estimate_run_normal_profile(paths)
    assert plain is not None
    manual = _manual(_bitten(10), cell_id="m1")
    updated = with_manual_cells(plain, (manual,))
    assert updated.seed_count == updated.normal_bank.exemplar_count == plain.seed_count + 1
    restored = with_manual_cells(updated, ())
    assert restored.seed_count == plain.seed_count == plain.normal_bank.exemplar_count


# --- history ------------------------------------------------------------------------------------------------------


def test_history_is_a_stack_per_session_with_a_limit() -> None:
    history = BankHistory(limit=3)
    for index in range(5):
        history.push(BankEdit(KIND_ADD if index % 2 else KIND_REMOVE, "a" if index < 4 else "b", count=index))
    assert len(history) == 3
    assert history.peek("b").count == 4 and history.peek("a").count == 3
    assert history.pop("a").count == 3 and history.pop().count == 4 and history.pop().count == 2
    assert history.pop() is None and not history
    history.push(BankEdit(KIND_ADD, "a", saved_results=object()))
    history.drop_results()
    assert history.peek().saved_results is None
    history.clear("a")
    assert history.peek() is None
