"""Stage 2 of the bank of normal cells in the program: the bank window (several examples chosen, odd
examples, quality, bank file) and the controller behind it («not an error → normal», taking examples
out, undo, the bank file, saving and opening a project)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from kraken_core.analysis_protocol import AnalysisProfileKind
from PyQt6.QtCore import QPoint, QSettings, Qt
from PyQt6.QtWidgets import QMenu

from karakal.core import bank_io
from karakal.core.analytics import collect_frame_records
from karakal.core.bank_edit import (
    CODE_DEBRIS,
    CODE_MERGE,
    CODE_SPLIT,
    NORM_BLOCK,
    NORM_OK,
    NORM_WARN,
    apply_exclusions,
    exemplar_key,
    present_keys,
)
from karakal.core.bank_outliers import WARN_FEW_EXAMPLES, WARN_MANY_OUTLIERS
from karakal.core.cell_error_analysis import CellErrorConfig
from karakal.core.domain import BuildOptions
from karakal.core.image_io import _grayscale_array_to_qimage
from karakal.core.normal_bank import NormalBank, apply_manual_cells
from karakal.core.synthetic_masks import SyntheticLayout, synthetic_frame
from karakal.ui.cell_bank_dialog import CellBankDialog
from karakal.ui.i18n import Translator
from karakal.ui.ui_constants import FOLDER_CELL_CLASS_ROLE, FOLDER_ORIGINAL_ROLE

from test_bank_edit import _bank, _bitten, _manual, _wide

KINDS = {"bite": 1, "cut_corner": 1, "split": 1, "debris": 1, "bridge": 1}
WIDE_LAYOUT = SyntheticLayout(cell_width=27, cell_height=53, pitch_x=60, pitch_y=90)


class _Profile:
    def __init__(self, bank: NormalBank) -> None:
        self.normal_bank = bank
        self.frame_id = "run:x"
        self.markup_report = None


def _dialog(qtbot, bank: NormalBank) -> CellBankDialog:
    dialog = CellBankDialog(
        Translator("en").tr, layer_name="L", geometry_sensitivity=40, shape_limit=CellErrorConfig().effective_shape_limit()
    )
    qtbot.addWidget(dialog)
    dialog.set_profile(_Profile(bank))
    return dialog


# --- the bank window ------------------------------------------------------------------------------------------


def test_several_examples_are_chosen_and_asked_to_be_removed_together(qtbot) -> None:
    dialog = _dialog(qtbot, _bank())
    removed: list = []
    dialog.removeExamplesRequested.connect(removed.append)
    assert not dialog.remove_button.isEnabled()
    selection = dialog.gallery_view.selectionModel()
    for row in (0, 2, 5):
        selection.select(dialog.gallery_model.index(row), selection.SelectionFlag.Select)
    assert len(dialog.selected_entries()) == 3 and dialog.remove_button.isEnabled()
    assert "3" in dialog.remove_button.text()
    dialog.remove_button.click()
    assert len(removed) == 1 and len(removed[0]) == 3
    assert {entry.origin for entry in removed[0]} == {"run"}, "examples of the run are listed too"


def test_odd_examples_are_marked_sorted_and_filtered_and_the_mark_changes_nothing(qtbot) -> None:
    base = _bank(2)
    bank = apply_manual_cells(base, [_manual(_wide(), cell_id="w1"), _manual(_bitten(14), cell_id="b1")])
    dialog = _dialog(qtbot, bank)
    marked = [entry for entry in dialog.gallery_model.entries if entry.outlier]
    assert len(marked) >= 2 and {entry.cell_id for entry in marked} >= {"w1", "b1"}
    assert all(entry.outlier_reasons for entry in marked)
    dialog.order_combo.setCurrentIndex(dialog.order_combo.findData("outlier"))
    shown = dialog.gallery_model.entries
    assert [entry.outlier for entry in shown[: len(marked)]] == [True] * len(marked)
    dialog.show_combo.setCurrentIndex(dialog.show_combo.findData("outliers"))
    assert dialog.gallery_model.rowCount() == len(marked)
    assert all(entry.outlier for entry in dialog.gallery_model.entries)
    # Only shown: the bank has all its examples and the same id.
    assert dialog._bank.bank_id == bank.bank_id and dialog._bank.exemplar_count == base.exemplar_count + 2


def test_quality_panel_names_the_problem_and_says_when_all_is_well(qtbot) -> None:
    good = _dialog(qtbot, _bank(6))
    assert "✓" in good.quality_label.text() and not good.quality.warnings
    full = _bank(6)
    thin = _dialog(qtbot, apply_exclusions(full, sorted(present_keys(full))[2:]))
    assert thin.quality.has(WARN_FEW_EXAMPLES) and "⚠" in thin.quality_label.text()
    odd = apply_manual_cells(
        _bank(2), [_manual(np.full((40, 26 + index % 6), 255, dtype=np.uint8), cell_id=f"o{index}") for index in range(60)]
    )
    many = _dialog(qtbot, odd)
    assert many.quality.has(WARN_MANY_OUTLIERS) and "⚠" in many.quality_label.text()
    none = _dialog(qtbot, NormalBank(source="session", status="insufficient"))
    assert not none.quality.ready


def test_window_asks_for_undo_and_for_the_bank_file(qtbot) -> None:
    dialog = _dialog(qtbot, _bank())
    asked: list[str] = []
    for name in ("undoRequested", "saveFileRequested", "attachFileRequested", "detachFileRequested"):
        getattr(dialog, name).connect(lambda name=name: asked.append(name))
    assert not dialog.undo_button.isEnabled() and not dialog.detach_file_button.isEnabled()
    dialog.set_file_state("", "", False)
    own = dialog.file_label.text()
    dialog.set_file_state("C:/banks/x.json", "abc123", True)
    assert dialog.undo_button.isEnabled() and dialog.detach_file_button.isEnabled()
    attached_text = dialog.file_label.text()
    assert "C:/banks/x.json" in attached_text and attached_text != own
    dialog.set_file_state("C:/banks/x.json", "abc123", True, unavailable=True)
    assert dialog.detach_file_button.isEnabled()
    assert "C:/banks/x.json" in dialog.file_label.text() and dialog.file_label.text() != attached_text
    dialog.undo_button.click()
    dialog.undo_shortcut.activated.emit()
    dialog.save_file_button.click()
    dialog.attach_file_button.click()
    dialog.detach_file_button.click()
    assert asked == ["undoRequested", "undoRequested", "saveFileRequested", "attachFileRequested", "detachFileRequested"]


# --- a layer in the program -------------------------------------------------------------------------------------


def _save(folder: Path, name: str, mask) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    assert _grayscale_array_to_qimage((np.asarray(mask) > 0).astype("uint8") * 255).save(str(folder / name))


class Session:
    def __init__(self, tmp_path: Path, qtbot, *, wide_layer: bool = False) -> None:
        from karakal.app.main_window import KarakalWidget

        self.tmp, self.qtbot = tmp_path, qtbot
        for index in range(6):
            name = f"F_{index:04d}.png"
            _save(tmp_path / "src", name, np.zeros((480, 640)))
            kinds = KINDS if index < 3 else {}
            _save(tmp_path / "o", name, synthetic_frame(kinds, seed=500 + index).mask)
            if wide_layer:
                _save(tmp_path / "w", name, synthetic_frame(kinds, layout=WIDE_LAYOUT, seed=600 + index).mask)
        self.widget = KarakalWidget(settings=QSettings(str(tmp_path / "k.ini"), QSettings.Format.IniFormat))
        qtbot.addWidget(self.widget)
        self.presenter = p = self.widget._presenter
        p._on_analysis_profile_changed(AnalysisProfileKind.GRID_DEFECTS.value)
        self.items = {}
        for label in ("o", "w") if wide_layer else ("o",):
            item = p._append_folder_item(tmp_path / label, checked=True)
            item.setData(FOLDER_ORIGINAL_ROLE, str(tmp_path / "src"))
            self.items[label] = item
        p._refresh_folder_rows()
        p._on_build_finished(collect_frame_records(p._checked_model_specs(), BuildOptions(union_layer_frames=True)))
        qtbot.waitUntil(lambda: p._worker_thread is None, timeout=120000)
        self.state = p._current_tab_state()
        if not self.state.grid_inspection_payloads_by_model:
            self.full_run()
        self.widget.app_mode_combo.setCurrentIndex(self.widget.app_mode_combo.findData("grid_inspection"))
        p._refresh_grid_inspection_errors_panel(self.state, force_full=True)
        self.ctl = p._bank_controller
        self.ids = {label: str(p._model_id_for_folder_item(item)) for label, item in self.items.items()}
        self.notes: list[str] = []
        self.asked: list[tuple[str, str]] = []
        self.answer = True
        self.plans: list = []
        self.plan_answer = False
        self.ctl._notify = self.notes.append
        self.ctl._confirm = self._confirm
        self.ctl._warn_about_plan = self._warn

    def _confirm(self, title, text, *, yes, no=None) -> bool:
        self.asked.append((title, text))
        return self.answer

    def _warn(self, plan) -> bool:
        self.plans.append(plan)
        return self.plan_answer

    def full_run(self) -> None:
        self.presenter._start_compute_grid_inspection(self.state)
        self.qtbot.waitUntil(lambda: self.presenter._worker_thread is None, timeout=180000)

    def wait_recompute(self) -> None:
        self.qtbot.waitUntil(lambda: not self.ctl.busy, timeout=180000)

    def profile(self, label: str):
        return self.state.grid_inspection_run_profiles[self.ids[label]]

    def bank_id(self, label: str = "o") -> str:
        return self.profile(label).normal_bank.bank_id

    def signatures(self, label: str = "o") -> dict:
        layers = self.state.grid_inspection_payloads_by_model[self.ids[label]]
        return {
            layer: {frame: tuple(repr(cell) for cell in result.per_cell_results) for frame, result in frames.items()}
            for layer, frames in layers.items()
        }

    def rows(self, *types: str) -> list[dict]:
        entries = list(self.presenter._iter_grid_inspection_error_payloads(self.state))
        return [dict(entry) for entry in entries if not types or entry["error_type"] in types]

    def items_of(self, rows):
        return self.ctl.items_from_error_rows(rows, self.state)

    def addable_row(self) -> dict:
        return next(row for row in self.rows("broken_geometry") if self.items_of([row])[0].verdict.action == NORM_OK)


@pytest.fixture
def session(tmp_path, qtbot):
    return Session(tmp_path, qtbot)


def test_the_layer_has_findings_to_work_with(session) -> None:
    assert session.profile("o").normal_bank.ready and session.rows("broken_geometry")
    assert session.rows("merged_contour") and session.rows("small_artifact")


def test_a_selection_is_sorted_into_added_asked_and_refused(session) -> None:
    items = session.items_of(session.rows())
    by_action = {action: [i for i in items if i.verdict.action == action] for action in (NORM_OK, NORM_WARN, NORM_BLOCK)}
    codes = {item.verdict.code for item in items}
    assert CODE_MERGE in codes and CODE_DEBRIS in codes
    assert all(item.verdict.code in (CODE_MERGE, CODE_SPLIT) for item in by_action[NORM_BLOCK])
    assert by_action[NORM_OK] and by_action[NORM_WARN] and by_action[NORM_BLOCK]

    before_bank, before_results = session.bank_id(), session.signatures()
    session.plan_answer = False
    report = session.ctl.add_selection_to_norm(session.rows("merged_contour"))
    # Nothing may be added: the only objects are refused; one common note, no change.
    assert session.plans and session.plans[-1].blocked and not session.plans[-1].addable
    assert report.added == 0 and len(report.blocked) == len(session.rows("merged_contour"))
    assert session.bank_id() == before_bank and session.signatures() == before_results and not session.ctl.can_undo()

    # Debris is asked about once for the whole selection; the answer «no» leaves it out.
    session.plans.clear()
    report = session.ctl.add_selection_to_norm(session.rows("small_artifact"))
    assert len(session.plans) == 1 and session.plans[0].ask and report.added == 0 and report.declined
    assert session.bank_id() == before_bank
    # «Add anyway»: they are added, with a hint that debris does not change the result.
    session.notes.clear()
    session.plan_answer = True
    report = session.ctl.add_selection_to_norm(session.rows("small_artifact")[:1])
    session.wait_recompute()
    assert report.added == 1 and report.debris_added == 1 and session.bank_id() != before_bank
    assert session.notes and any("мусор" in note.lower() or "debris" in note.lower() for note in session.notes)


def test_not_an_error_changes_only_what_it_concerns_and_the_quick_result_equals_the_full_one(session) -> None:
    row = session.addable_row()
    bank_before, results_before = session.bank_id(), session.signatures()
    with session.qtbot.waitSignal(session.ctl.recomputeFinished, timeout=180000):
        report = session.ctl.add_selection_to_norm([row])
    assert report.added == 1 and report.recompute_started and session.ctl.can_undo()
    outcome = session.ctl.last_recompute
    assert outcome is not None and outcome.layer_frames >= 1
    assert session.bank_id() != bank_before
    assert session.ctl.status_suffix()
    quick = session.signatures()
    assert quick != results_before
    # Only findings can go: no frame gets a finding it did not have, frames without findings are as they were.
    for layer in results_before:
        for frame, cells in results_before[layer].items():
            assert len(quick[layer][frame]) <= len(cells), (layer, frame)
            if not cells:
                assert quick[layer][frame] == cells
    # A full recalculation gives the same results.
    session.full_run()
    assert session.signatures() == quick


def test_add_then_undo_gives_the_bank_and_the_results_back_also_before_the_calculation_ends(session) -> None:
    row = session.addable_row()
    bank_before, results_before = session.bank_id(), session.signatures()
    with session.qtbot.waitSignal(session.ctl.recomputeFinished, timeout=180000):
        session.ctl.add_selection_to_norm([row])
    assert session.signatures() != results_before
    assert session.ctl.undo()
    assert session.bank_id() == bank_before and session.signatures() == results_before
    assert not session.ctl.can_undo() and not session.ctl.status_suffix()
    assert not session.ctl.undo(), "nothing left to take back"

    # Taken back at once, before the quick calculation ends: its late result is thrown away.
    session.ctl.add_selection_to_norm([row])
    assert session.ctl.undo()
    session.wait_recompute()
    session.qtbot.wait(200)
    assert session.bank_id() == bank_before and session.signatures() == results_before


def test_taking_examples_out_asks_changes_the_bank_and_can_be_taken_back(session) -> None:
    bank = session.profile("o").normal_bank
    entries = [SimpleNamespace(origin="run", view=view, cell_id="") for view in bank.exemplar_views[:3]]
    keys = {exemplar_key(entry.view) for entry in entries}
    signature_before = session.presenter._grid_markup_signature()
    session.answer = False
    assert not session.ctl.remove_examples(session.ids["o"], entries)
    assert session.asked and session.bank_id() == bank.bank_id and not session.ctl.excluded_keys(session.ids["o"])
    session.asked.clear()
    session.answer = True
    assert session.ctl.remove_examples(session.ids["o"], entries)
    assert len(session.asked) == 1
    assert set(session.ctl.excluded_keys(session.ids["o"])) == keys
    edited = session.profile("o").normal_bank
    assert edited.bank_id != bank.bank_id and not (keys & present_keys(edited))
    assert session.presenter._grid_markup_signature() != signature_before
    assert session.presenter._grid_matrix_needs_rerun(session.state)
    # A full calculation uses the bank without them (the cache of banks does not bring the old one back).
    session.full_run()
    assert session.bank_id() == edited.bank_id and not (keys & present_keys(session.profile("o").normal_bank))
    assert not session.presenter._grid_matrix_needs_rerun(session.state)
    assert session.ctl.undo()
    assert session.bank_id() == bank.bank_id and session.presenter._grid_markup_signature() == signature_before
    session.full_run()
    assert session.bank_id() == bank.bank_id


def test_exclusions_and_the_bank_file_stay_with_the_layer_in_a_project(session, tmp_path) -> None:
    from karakal.app.main_window import KarakalWidget
    from karakal.core.project_store import PROJECT_SUFFIX

    bank = session.profile("o").normal_bank
    entries = [SimpleNamespace(origin="run", view=view, cell_id="") for view in bank.exemplar_views[:2]]
    session.ctl.remove_examples(session.ids["o"], entries, confirm=False)
    keys = set(session.ctl.excluded_keys(session.ids["o"]))
    assert keys
    payload = session.presenter._build_folder_manager_payload()["folders"][0]
    assert set(payload["bank_excluded"]) == keys and payload["bank_file_path"] == ""

    def layer_keys(widget) -> set[str]:
        presenter = widget._presenter
        item = presenter.folder_list.item(0)
        return set(presenter._bank_controller.excluded_keys(str(presenter._model_id_for_folder_item(item))))

    # An old project has none of the new keys: the layer opens as it was.
    old = {name: value for name, value in payload.items() if not name.startswith("bank_")}
    other = KarakalWidget(settings=QSettings(str(tmp_path / "other.ini"), QSettings.Format.IniFormat))
    session.qtbot.addWidget(other)
    other._presenter._apply_folder_manager_payload({"folders": [old]}, keep_missing=True)
    assert layer_keys(other) == set()
    other._presenter._apply_folder_manager_payload({"folders": [payload]}, keep_missing=True)
    assert layer_keys(other) == keys

    # The project itself: saved and opened again.
    projects = session.presenter._project_controller
    folder = projects.save(session.state, folder=tmp_path / f"run{PROJECT_SUFFIX}", wait=True)
    session.qtbot.wait(300)
    session.qtbot.waitUntil(lambda: projects._thread is None and projects._pending is None, timeout=30000)
    reopened = KarakalWidget(settings=QSettings(str(tmp_path / "third.ini"), QSettings.Format.IniFormat))
    session.qtbot.addWidget(reopened)
    assert reopened._presenter._project_controller.open(folder)
    assert layer_keys(reopened) == keys


def test_context_menu_adds_the_chosen_rows_and_undo_comes_from_the_shortcut(session, monkeypatch) -> None:
    presenter, widget = session.presenter, session.widget
    error_list = widget.grid_inspection_error_list
    assert error_list.selectionMode() == error_list.SelectionMode.ExtendedSelection
    assert error_list.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    texts: list[list[str]] = []

    def choose(menu, *_args):
        texts.append([action.text() for action in menu.actions()])
        return menu.actions()[0]

    monkeypatch.setattr(QMenu, "exec", choose)
    geometry = [
        index
        for index in range(error_list.count())
        if (error_list.item(index).data(Qt.ItemDataRole.UserRole) or {}).get("error_type") == "broken_geometry"
    ]
    assert len(geometry) >= 2
    for index in geometry[:2]:
        error_list.item(index).setSelected(True)
    assert len(presenter._selected_grid_error_rows()) == 2
    bank_before = session.bank_id()
    presenter._on_grid_inspection_error_context(QPoint(2, 2))
    assert "2" in texts[0][0] and len(texts[0]) == 2
    session.wait_recompute()
    assert session.ctl.can_undo()
    # The window's shortcut takes it back.
    widget.bank_undo_shortcut.activated.emit()
    session.wait_recompute()
    assert session.bank_id() == bank_before and not session.ctl.can_undo()


def test_findings_picked_in_the_frame_window_go_to_the_norm_the_same_way(session) -> None:
    row = session.addable_row()
    record = next(record for record in session.state.build_result.records if str(record.key) == row["record_key"])
    stored = session.state.grid_inspection_payloads_by_model[session.ids["o"]]["binary"][str(record.key)]
    cell = next(cell for cell in stored.per_cell_results if tuple(cell.bbox) == tuple(row["bbox"]))
    merged = next(
        cell
        for result in session.state.grid_inspection_payloads_by_model[session.ids["o"]]["binary"].values()
        for cell in result.per_cell_results
        if "merged_contour" in cell.reasons
    )
    details = SimpleNamespace(_record=record)
    bank_before = session.bank_id()
    session.plan_answer = False
    # A merge is refused whatever is picked with it; the usual cell is added.
    with session.qtbot.waitSignal(session.ctl.recomputeFinished, timeout=180000):
        report = session.ctl.add_cells_from_frame(details, [cell, merged])
    assert report.added == 1 and len(report.blocked) == 1 and session.bank_id() != bank_before
    assert session.ctl.undo() and session.bank_id() == bank_before


def test_a_layer_without_edits_signs_as_before_and_one_with_edits_differs(session) -> None:
    from karakal.app.bank_controller import BankController

    item = session.items["o"]
    assert BankController.signature_part(item) == ()
    bank = session.profile("o").normal_bank
    session.ctl.remove_examples(
        session.ids["o"], [SimpleNamespace(origin="run", view=bank.exemplar_views[0], cell_id="")], confirm=False
    )
    assert BankController.signature_part(item) != ()


def test_exclusions_missing_from_the_new_bank_do_not_turn_recompute_yellow_after_a_full_run(session, monkeypatch) -> None:
    from karakal.ui.ui_constants import FOLDER_BANK_EXCLUDED_ROLE

    model_id = session.ids["o"]
    session.items["o"].setData(FOLDER_BANK_EXCLUDED_ROLE, ["0123456789abcdef"])
    # The run starts without a bank of the layer: its signature counts every exclusion.
    session.state.grid_inspection_run_profiles.pop(model_id, None)
    session.full_run()
    assert session.profile("o").normal_bank.ready
    assert not session.presenter._grid_matrix_needs_rerun(session.state)

    # Without counting the signature again when the bank is ready the button would be yellow.
    monkeypatch.setattr(session.ctl, "refresh_run_signature", lambda *_args: None)
    session.state.grid_inspection_run_profiles.pop(model_id, None)
    session.full_run()
    assert session.presenter._grid_matrix_needs_rerun(session.state)


def test_a_click_with_ctrl_only_selects_and_opens_no_frame_window(session, monkeypatch) -> None:
    from PyQt6.QtWidgets import QApplication

    opened: list = []
    monkeypatch.setattr(session.presenter, "_open_record_details", lambda *a, **k: opened.append(a))
    item = session.widget.grid_inspection_error_list.item(0)
    monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: Qt.KeyboardModifier.ControlModifier))
    session.presenter._on_grid_inspection_error_item_clicked(item)
    assert not opened
    monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: Qt.KeyboardModifier.NoModifier))
    session.presenter._on_grid_inspection_error_item_clicked(item)
    assert opened


# --- the bank file between layers -------------------------------------------------------------------------------


@pytest.fixture
def two(tmp_path, qtbot):
    return Session(tmp_path, qtbot, wide_layer=True)


def test_a_bank_of_another_cell_size_is_connected_only_after_the_numbers_are_confirmed(two, tmp_path) -> None:
    own_bank = two.bank_id("w")
    path = two.ctl.save_file(two.ids["o"], str(tmp_path / "o.cell_bank.json"))
    file_id = bank_io.load_bank_file(path).bank_id
    two.answer = False
    assert not two.ctl.attach_file(two.ids["w"], path)
    assert two.asked and "%" in two.asked[0][1]
    assert two.ctl.file_info(two.ids["w"]) == ("", "") and two.bank_id("w") == own_bank
    two.asked.clear()
    two.answer = True
    assert two.ctl.attach_file(two.ids["w"], path)
    assert len(two.asked) == 1
    assert two.ctl.file_info(two.ids["w"]) == (path, file_id)
    assert two.profile("w").normal_bank.bank_id == file_id != own_bank
    assert two.presenter._grid_matrix_needs_rerun(two.state)
    two.full_run()
    assert two.profile("w").normal_bank.bank_id == file_id, "a full calculation uses the file's bank"
    assert two.ctl.attached_bank(two.ids["w"]) is not None
    # And back: the layer's own bank, from its masks.
    assert two.ctl.detach_file(two.ids["w"])
    two.full_run()
    assert two.bank_id("w") == own_bank and two.ctl.file_info(two.ids["w"]) == ("", "")


def test_a_bank_of_the_same_size_is_connected_without_asking(two, tmp_path) -> None:
    path = two.ctl.save_file(two.ids["w"], str(tmp_path / "w.cell_bank.json"))
    assert two.ctl.attach_file(two.ids["w"], path)
    assert not two.asked


def test_a_file_that_is_gone_or_changed_gives_a_message_and_the_layers_own_bank(two, tmp_path) -> None:
    own_bank = two.bank_id("w")
    path = two.ctl.save_file(two.ids["w"], str(tmp_path / "w.cell_bank.json"))
    file_id = bank_io.load_bank_file(path).bank_id
    two.ctl.attach_file(two.ids["w"], path)
    # The file now holds another bank than the one the project stored: path stays marked unavailable until detached.
    bank_io.save_bank_file(path, _bank(5, start=40))
    assert two.ctl.attached_bank(two.ids["w"]) is None
    assert two.notes and two.ctl.file_info(two.ids["w"]) == (path, file_id)
    assert two.ctl.is_file_unavailable(two.ids["w"])
    two.full_run()
    assert two.bank_id("w") == own_bank
    assert two.ctl.file_info(two.ids["w"]) == (path, file_id) and two.ctl.is_file_unavailable(two.ids["w"])
    assert two.ctl.detach_file(two.ids["w"])
    assert two.ctl.file_info(two.ids["w"]) == ("", "") and not two.ctl.is_file_unavailable(two.ids["w"])

    # A file that is gone: kept as unavailable until explicit detach.
    path2 = two.ctl.save_file(two.ids["w"], str(tmp_path / "w2.cell_bank.json"))
    file_id2 = bank_io.load_bank_file(path2).bank_id
    two.ctl.attach_file(two.ids["w"], path2)
    two.notes.clear()
    Path(path2).unlink()
    two.ctl.check_project_files()
    assert two.notes and two.ctl.file_info(two.ids["w"]) == (path2, file_id2)
    assert two.ctl.is_file_unavailable(two.ids["w"])
    two.full_run()
    assert two.bank_id("w") == own_bank
    assert two.ctl.detach_file(two.ids["w"])
    assert two.ctl.file_info(two.ids["w"]) == ("", "") and not two.ctl.is_file_unavailable(two.ids["w"])


def _pair_session(tmp_path: Path, qtbot) -> tuple[Session, str]:
    from karakal.core.pair_conflict import pair_key

    s = Session(tmp_path, qtbot, wide_layer=False)
    p = s.presenter
    # Add a second layer ("z") with the same layout and set ones/zeros so they form a pair.
    for index in range(6):
        name = f"F_{index:04d}.png"
        kinds = KINDS if index < 3 else {}
        _save(tmp_path / "z", name, synthetic_frame(kinds, seed=700 + index).mask)
    s.items["o"].setData(FOLDER_CELL_CLASS_ROLE, "ones")
    z_item = p._append_folder_item(tmp_path / "z", checked=True)
    z_item.setData(FOLDER_ORIGINAL_ROLE, str(tmp_path / "src"))
    z_item.setData(FOLDER_CELL_CLASS_ROLE, "zeros")
    s.items["z"] = z_item
    s.ids["z"] = str(p._model_id_for_folder_item(z_item))
    p._refresh_folder_rows()
    p._on_build_finished(collect_frame_records(p._checked_model_specs(), BuildOptions(union_layer_frames=True)))
    qtbot.waitUntil(lambda: p._worker_thread is None, timeout=120000)
    s.state = p._current_tab_state()
    s.full_run()
    s.widget.app_mode_combo.setCurrentIndex(s.widget.app_mode_combo.findData("grid_inspection"))
    p._refresh_pair_matrix()
    p._refresh_grid_inspection_errors_panel(s.state, force_full=True)
    key = pair_key(s.ids["o"], s.ids["z"])
    return s, key


def _select_matrix_layer(s: Session, selection: str) -> None:
    combo = s.widget.grid_matrix_layer_combo
    idx = combo.findData(selection)
    assert idx >= 0, f"{selection} not in grid_matrix_layer_combo"
    combo.setCurrentIndex(idx)
    s.presenter._on_grid_matrix_layer_selection_changed()
    # The layer switch finishes on a zero timer; a timer left for a later test fires into a collected window.
    s.qtbot.wait(100)


def test_pair_matrix_undo_clears_filtered_pair_cache_and_restores_findings(tmp_path, qtbot) -> None:
    s, key = _pair_session(tmp_path, qtbot)
    assert key in s.state.grid_inspection_payloads_by_pair
    # Render the pair matrix so state.grid_inspection_pair_filtered[key] is populated.
    _select_matrix_layer(s, key)
    s.presenter._refresh_pair_matrix()
    assert key in s.state.grid_inspection_pair_filtered
    before_pair = {
        frame: tuple(repr(cell) for cell in result.per_cell_results)
        for frame, result in s.state.grid_inspection_pair_filtered[key][2].items()
    }
    before_raw = {
        frame: tuple(repr(cell) for cell in result.per_cell_results)
        for frame, result in s.state.grid_inspection_payloads_by_pair[key].items()
    }

    # Switch to layer "o", add a finding to norm, wait for quick recompute.
    _select_matrix_layer(s, s.ids["o"])
    row = s.addable_row()
    with qtbot.waitSignal(s.ctl.recomputeFinished, timeout=180000):
        report = s.ctl.add_selection_to_norm([row])
    assert report.added == 1 and report.recompute_started
    # Re-render pair matrix after quick recompute so pair_filtered caches the post-edit state.
    _select_matrix_layer(s, key)
    s.presenter._refresh_pair_matrix()
    assert key in s.state.grid_inspection_pair_filtered
    cached_before_undo = s.state.grid_inspection_pair_filtered[key]

    # Ctrl+Z must drop the stale pair_filtered cache and restore the original pair findings on screen.
    s.widget.bank_undo_shortcut.activated.emit()
    qtbot.wait(50)
    after_raw = {
        frame: tuple(repr(cell) for cell in result.per_cell_results)
        for frame, result in s.state.grid_inspection_payloads_by_pair[key].items()
    }
    assert after_raw == before_raw
    assert s.state.grid_inspection_pair_filtered[key] is not cached_before_undo
    # The screen (grid_inspection_pair_filtered, rebuilt by _show_results / _refresh_pair_matrix) has the original findings.
    after_pair = {
        frame: tuple(repr(cell) for cell in result.per_cell_results)
        for frame, result in s.state.grid_inspection_pair_filtered[key][2].items()
    }
    assert after_pair == before_pair
    qtbot.wait(100)


def test_undo_with_newer_partner_layer_edit_keeps_pair_and_requires_full_rerun(tmp_path, qtbot) -> None:
    s, key = _pair_session(tmp_path, qtbot)
    assert key in s.state.grid_inspection_payloads_by_pair
    # Edit layer "o".
    _select_matrix_layer(s, s.ids["o"])
    row_o = s.addable_row()
    with qtbot.waitSignal(s.ctl.recomputeFinished, timeout=180000):
        s.ctl.add_selection_to_norm([row_o])

    # Edit partner layer "z" (newer edit touching the same pair).
    _select_matrix_layer(s, s.ids["z"])
    row_z = s.addable_row()
    with qtbot.waitSignal(s.ctl.recomputeFinished, timeout=180000):
        s.ctl.add_selection_to_norm([row_z])

    pair_after_both = dict(s.state.grid_inspection_payloads_by_pair[key])
    assert s.ctl.status_suffix()

    # Undo the older edit of layer "o": pair results must NOT be rolled back; fast note cleared; full rerun required.
    assert s.ctl.undo(s.ids["o"])
    assert s.state.grid_inspection_payloads_by_pair[key] == pair_after_both
    assert not s.ctl.status_suffix()
    assert s.ctl.needs_full_rerun
    assert s.presenter._grid_matrix_needs_rerun(s.state)

    # Even after undoing "z" too, full rerun is still required until full_run() completes.
    assert s.ctl.undo(s.ids["z"])
    assert s.ctl.needs_full_rerun
    assert s.presenter._grid_matrix_needs_rerun(s.state)

    s.full_run()
    assert not s.ctl.needs_full_rerun
    assert not s.presenter._grid_matrix_needs_rerun(s.state)
    qtbot.wait(100)
