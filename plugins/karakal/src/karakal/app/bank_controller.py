"""The operator's edits of a layer's bank of normal cells: «not an error → normal», taking examples out,
a bank from a file, undo, and the quick recalculation after an addition.

The presenter keeps the layer's data (hand-added cells, taken-out examples, the connected bank file)
in the folder list, as it always did for the hand-added cells; this controller changes them and
makes the presenter's stored bank, the bank window and the open frame windows follow. The logic of
what may be added and how the bank changes is in ``core`` (bank_edit, bank_outliers, bank_io,
bank_history, bank_recompute); here is only what needs the window.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from ..core import bank_io
from ..core.bank_edit import (
    CODE_DEBRIS,
    NormItem,
    NormPlan,
    classify_for_norm,
    examples_left,
    exemplar_key,
    plan_additions,
    signature_of_keys,
)
from ..core.bank_history import KIND_ADD, KIND_REMOVE, BankEdit, BankHistory
from ..core.bank_recompute import BankRecomputeWorker, RecomputeOutcome, apply_outcome, restore_saved
from ..core.grid_anomaly import GRID_DAMAGE_ALGORITHM_VERSION, with_bank_edits
from ..core.normal_bank import ManualCell
from ..core.pair_conflict import parse_pair_key
from ..ui.ui_constants import (
    FOLDER_BANK_EXCLUDED_ROLE,
    FOLDER_BANK_FILE_ROLE,
    FOLDER_LABEL_ROLE,
    FOLDER_MANUAL_CELLS_ROLE,
)

_LOGGER = logging.getLogger(__name__)

# Fewer examples than this left after taking some out: the confirmation says the bank gets thin (the
# hard minimum to build a bank from a run is 12 cells, see normal_bank.MIN_CELLS).
THIN_BANK_EXAMPLES = 30
# How many objects a warning lists by name before «and N more».
LISTED_OBJECTS = 8


@dataclass(slots=True)
class NormReport:
    """What a «not an error → normal» request did, for the window and for the tests."""

    added: int = 0
    debris_added: int = 0
    duplicates: int = 0
    blocked: list[NormItem] = field(default_factory=list)
    declined: list[NormItem] = field(default_factory=list)
    unreadable: int = 0
    recompute_started: bool = False
    edit: BankEdit | None = None


def finding_flags(cell: Any) -> tuple[str, ...]:
    """The ``reason:<code>`` flags the analysis keeps in a finding's feature snapshot (without prefix)."""

    return tuple(
        str(key)[len("reason:") :]
        for key, value in (getattr(cell, "feature_snapshot", ()) or ())
        if str(key).startswith("reason:") and value
    )


def item_from_cell(record_key: str, record_name: str, cell: Any) -> NormItem:
    """A finding of the frame result as the plan of an addition reads it."""

    reasons = tuple(str(reason) for reason in (getattr(cell, "reasons", ()) or ()))
    bbox = tuple(int(value) for value in (getattr(cell, "bbox", (0, 0, 1, 1)) or (0, 0, 1, 1))[:4])
    return NormItem(str(record_key), str(record_name), bbox, classify_for_norm(reasons, finding_flags(cell)))  # type: ignore[arg-type]


class BankController(QObject):
    """Edits of the layers' banks for one presenter."""

    recomputeFinished = pyqtSignal(object)  # RecomputeOutcome, or None when it was cancelled or failed

    def __init__(self, presenter) -> None:
        super().__init__()
        self._p = presenter
        self.history = BankHistory()
        self._thread: QThread | None = None
        self._worker: BankRecomputeWorker | None = None
        self._generation = 0
        self._retired: set[QThread] = set()
        self._files: dict[str, tuple[float, bank_io.BankFile]] = {}
        self._unavailable_errors: dict[str, tuple[str, str]] = {}
        # What the last quick recalculation did (for the status line and the tests).
        self.last_recompute: RecomputeOutcome | None = None
        self.fast_layers: dict[str, int] = {}
        self.needs_full_rerun: bool = False
        # The bank edits of every layer when the last full run started (exclusions, bank file).
        self._run_inputs: dict[str, tuple] = {}

    # --- Data kept with a layer ----------------------------------------------------------------------

    def _item(self, model_id: str):
        return self._p._folder_item_for_model_id(str(model_id))

    def excluded_keys(self, model_id: str) -> tuple[str, ...]:
        item = self._item(model_id)
        return tuple(str(key) for key in (item.data(FOLDER_BANK_EXCLUDED_ROLE) or ()) if str(key)) if item is not None else ()

    def _set_excluded(self, model_id: str, keys: Sequence[str]) -> None:
        item = self._item(model_id)
        if item is not None:
            item.setData(FOLDER_BANK_EXCLUDED_ROLE, sorted({str(key) for key in keys if str(key)}))

    def file_info(self, model_id: str) -> tuple[str, str]:
        """(path, bank id) of the bank file connected to the layer; empty strings when none."""

        item = self._item(model_id)
        value = item.data(FOLDER_BANK_FILE_ROLE) if item is not None else None
        if isinstance(value, dict) and value.get("path"):
            return str(value.get("path") or ""), str(value.get("bank_id") or "")
        return "", ""

    def is_file_unavailable(self, model_id: str) -> bool:
        """True when the layer's connected bank file could not be read and waits to be disconnected."""

        item = self._item(model_id)
        value = item.data(FOLDER_BANK_FILE_ROLE) if item is not None else None
        return bool(isinstance(value, dict) and value.get("path") and value.get("unavailable"))

    def _set_file(self, model_id: str, path: str = "", bank_id: str = "", *, unavailable: bool = False) -> None:
        item = self._item(model_id)
        if item is not None:
            if path:
                payload: dict[str, Any] = {"path": str(path), "bank_id": str(bank_id)}
                if unavailable:
                    payload["unavailable"] = True
                item.setData(FOLDER_BANK_FILE_ROLE, payload)
            else:
                item.setData(FOLDER_BANK_FILE_ROLE, None)

    def manual_payloads(self, model_id: str) -> list[dict]:
        item = self._item(model_id)
        return [dict(cell) for cell in (item.data(FOLDER_MANUAL_CELLS_ROLE) or [])] if item is not None else []

    def _set_manual_payloads(self, model_id: str, payloads: list[dict]) -> None:
        item = self._item(model_id)
        if item is not None:
            item.setData(FOLDER_MANUAL_CELLS_ROLE, [dict(cell) for cell in payloads])

    @staticmethod
    def signature_part(item, bank: Any = None) -> tuple:
        """What goes into the layer's signature (``item``: its row of the folder list) besides the markup
        folder and the hand-added cells: nothing for a layer without edits (so the signature of an old
        project stays as it was)."""

        keys = signature_of_keys(item.data(FOLDER_BANK_EXCLUDED_ROLE) or (), bank)
        value = item.data(FOLDER_BANK_FILE_ROLE)
        file_id = (
            str(value.get("bank_id") or "")
            if isinstance(value, dict) and value.get("path") and not value.get("unavailable")
            else ""
        )
        return (keys, file_id) if keys or file_id else ()

    def layer_signature_part(self, item, model_id: str) -> tuple:
        state = self._p._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        profile = profiles.get(str(model_id)) if isinstance(profiles, dict) else None
        base_bank = None
        if profile is not None:
            base_bank = profile.base_bank if profile.base_bank is not None else profile.normal_bank
        return self.signature_part(item, base_bank)

    # --- The bank file connected to the layer --------------------------------------------------------

    def attached_bank(self, model_id: str, *, notify: bool = True):
        """The bank of the layer's file, or None when there is none (or it cannot be used: then the
        operator is told, the path stays marked unavailable until disconnected, and the layer uses its own bank)."""

        path, expected = self.file_info(model_id)
        if not path:
            return None
        try:
            stamp = Path(path).stat().st_mtime
        except OSError:
            stamp = -1.0
        cached = self._files.get(path)
        if cached is not None and cached[0] == stamp and (not expected or cached[1].bank_id == expected):
            if self.is_file_unavailable(model_id):
                self._set_file(model_id, path, expected, unavailable=False)
                self._unavailable_errors.pop(model_id, None)
            return cached[1].bank
        try:
            loaded = bank_io.load_bank_file(path, expected)
        except bank_io.BankFileError as error:
            self._files.pop(path, None)
            self._set_file(model_id, path, expected, unavailable=True)
            self._drop_profile(model_id)
            dialog = (getattr(self._p, "_cell_bank_dialogs", None) or {}).get(model_id)
            if dialog is not None:
                dialog.set_file_state(path, expected, self.can_undo(model_id), unavailable=True)
            prev = self._unavailable_errors.get(model_id)
            self._unavailable_errors[model_id] = (path, error.code)
            if notify and prev != (path, error.code):
                self._notify(self._file_error_text(error, path))
            return None
        self._files[path] = (stamp, loaded)
        if self.is_file_unavailable(model_id):
            self._set_file(model_id, path, expected, unavailable=False)
        self._unavailable_errors.pop(model_id, None)
        return loaded.bank

    def request_fields(self, model_id: str) -> dict:
        """Edits to put into the layer's ``RunProfileRequest``."""

        return {"excluded_keys": self.excluded_keys(model_id), "attached_bank": self.attached_bank(model_id)}

    def _file_error_text(self, error: bank_io.BankFileError, path: str) -> str:
        key = {
            bank_io.CODE_MISSING: "bank_file.error_missing",
            bank_io.CODE_CHANGED: "bank_file.error_changed",
            bank_io.CODE_SCHEMA: "bank_file.error_schema",
        }.get(error.code, "bank_file.error_damaged")
        return self._p._t(key, path=path)

    def _drop_profile(self, model_id: str) -> None:
        """Forget the layer's stored profile (its bank came from a file that cannot be used): the
        layer's own bank is made again when needed."""

        state = self._p._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        if isinstance(profiles, dict):
            profiles.pop(model_id, None)

    def check_project_files(self) -> None:
        """A project was opened: a layer whose bank file is gone or changed says so and uses its own bank."""

        for row in range(self._p.folder_list.count()):
            model_id = str(self._p._model_id_for_folder_item(self._p.folder_list.item(row)) or "")
            if self.file_info(model_id)[0]:
                self.attached_bank(model_id)

    # --- The layer's profile follows the edits -------------------------------------------------------

    def refresh_profile(self, model_id: str, *, attached: Any = None):
        """Make the layer's stored profile from its base bank and the current edits; returns it."""

        state = self._p._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        profile = profiles.get(model_id) if isinstance(profiles, dict) else None
        cells = self._p._folder_manual_cells(model_id)
        if profile is not None:
            profile = with_bank_edits(profile, cells, self.excluded_keys(model_id), attached)
            profiles[model_id] = profile
        return profile

    # --- Messages --------------------------------------------------------------------------------------

    def _notify(self, text: str) -> None:
        QMessageBox.information(self._p._view, self._p._t("dialog.info_title"), text)

    def _confirm(self, title: str, text: str, *, yes: str, no: str | None = None) -> bool:
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self._p._view)
        yes_button = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
        no_button = box.addButton(no or self._p._t("bank_norm.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(no_button)
        box.exec()
        return box.clickedButton() is yes_button

    def _names(self, items: Sequence[NormItem]) -> str:
        shown = [f"• {item.record_name}  {tuple(item.bbox)}  — {self._p._t('bank_norm.code.' + (item.verdict.code or 'ok'))}" for item in items[:LISTED_OBJECTS]]
        if len(items) > LISTED_OBJECTS:
            shown.append(self._p._t("bank_norm.more", count=len(items) - LISTED_OBJECTS))
        return "\n".join(shown)

    def _warn_about_plan(self, plan: NormPlan) -> bool:
        """One common question for a selection: the objects that cannot be added are named and skipped;
        the ones that may be wrong to add are named too, and the operator decides for all of them.
        True when those may be added anyway."""

        t = self._p._t
        parts: list[str] = []
        if plan.blocked:
            parts.append(t("bank_norm.blocked", count=len(plan.blocked)) + "\n" + self._names(plan.blocked))
        if plan.ask:
            parts.append(t("bank_norm.ask", count=len(plan.ask)) + "\n" + self._names(plan.ask))
        if not plan.ask:
            self._notify("\n\n".join(parts))
            return False
        return self._confirm(
            t("bank_norm.title"),
            "\n\n".join(parts),
            yes=t("bank_norm.add_anyway"),
            no=t("bank_norm.skip_these") if plan.addable else t("bank_norm.cancel"),
        )

    def remember(self, model_id: str, kind: str, count: int = 1) -> BankEdit:
        """Put the layer's present edits in the history, before something changes them."""

        return self.history.push(
            BankEdit(
                kind,
                model_id,
                manual_before=self.manual_payloads(model_id),
                excluded_before=list(self.excluded_keys(model_id)),
                count=count,
            )
        )

    # --- Not an error: add to the normal cells -----------------------------------------------------------

    def layer_of_view(self) -> str:
        state = self._p._current_tab_state()
        if state is None:
            return ""
        return str(self._p._matrix_layer_model_id(state) or self._p._grid_inspection_model_id_for_state(state) or "")

    def items_from_error_rows(self, rows: Sequence[dict], state) -> list[NormItem]:
        """Selected rows of the error list as items of the plan (the verdict from the finding itself)."""

        model_id = self.layer_of_view()
        stored = self._layer_results(state, model_id)
        items = []
        for row in rows:
            record_key = str(row.get("record_key") or "")
            bbox = tuple(int(value) for value in (row.get("bbox") or (0, 0, 1, 1))[:4])
            cell = self._find_cell(stored.get(record_key), bbox, row.get("cell_index"))
            if cell is not None:
                items.append(item_from_cell(record_key, str(row.get("record_name") or record_key), cell))
                continue
            reasons = tuple(str(reason) for reason in (row.get("reasons") or ()))
            items.append(NormItem(record_key, str(row.get("record_name") or record_key), bbox, classify_for_norm(reasons)))
        return items

    @staticmethod
    def _layer_results(state, model_id: str) -> dict:
        by_model = getattr(state, "grid_inspection_payloads_by_model", {}) or {}
        layers = by_model.get(str(model_id)) or {}
        return dict(layers.get("binary") or layers.get("confidence") or {})

    @staticmethod
    def _find_cell(result, bbox: tuple, index: Any = None):
        cells = tuple(getattr(result, "per_cell_results", ()) or ()) if result is not None else ()
        if isinstance(index, int) and 0 <= index < len(cells) and tuple(int(v) for v in cells[index].bbox[:4]) == tuple(bbox):
            return cells[index]
        return next((cell for cell in cells if tuple(int(v) for v in cell.bbox[:4]) == tuple(bbox)), None)

    def add_selection_to_norm(self, rows: Sequence[dict]) -> NormReport:
        """«Not an error → normal» for the selected rows of the error list."""

        state = self._p._current_tab_state()
        model_id = self.layer_of_view()
        if state is None or not model_id or not rows:
            return NormReport()
        return self.add_items_to_norm(model_id, self.items_from_error_rows(rows, state))

    def add_cells_from_frame(self, details, cells: Sequence[Any]) -> NormReport:
        """«Not an error → normal» for findings picked in the frame window."""

        record = getattr(details, "_record", None)
        model_id = self.layer_of_view()
        if record is None or not model_id or not cells:
            return NormReport()
        name = str(getattr(record, "display_name", "") or record.key)
        return self.add_items_to_norm(model_id, [item_from_cell(str(record.key), name, cell) for cell in cells])

    def _read_cells(self, model_id: str, items: Sequence[NormItem], state) -> tuple[list[tuple[NormItem, Any]], int]:
        """The cells of the items cut from the layer's masks (each mask is read and split once)."""

        from ..core.cell_components import extract_components
        from ..core.grid_anomaly import _load_cv2_grayscale_image
        from ..core.normal_bank import cell_at, exemplar_view, shape_descriptor
        from ..ui.cell_bank_dialog import CellQuery

        records = {str(record.key): record for record in (getattr(state.build_result, "records", ()) or ())}
        by_path: dict[str, Any] = {}
        found: list[tuple[NormItem, Any]] = []
        missing = 0
        for item in items:
            record = records.get(item.record_key)
            path = self._p._grid_inspection_layer_source_path_for_record(record, model_id, "binary") if record is not None else ""
            if not path or not Path(path).is_file():
                missing += 1
                continue
            if path not in by_path:
                image = _load_cv2_grayscale_image(Path(path))
                by_path[path] = (extract_components(image), Path(path).name) if image is not None else None
            loaded = by_path[path]
            piece = cell_at(loaded[0], item.bbox) if loaded is not None else None
            if piece is None:
                missing += 1
                continue
            components, frame = loaded
            found.append((item, CellQuery(frame, exemplar_view(piece, components.labels, frame), shape_descriptor(piece, components.labels))))
        return found, missing

    def add_items_to_norm(self, model_id: str, items: Sequence[NormItem]) -> NormReport:
        from ..core.cell_error_analysis import CellErrorConfig, bank_verdict

        report = NormReport()
        p = self._p
        state = p._current_tab_state()
        if state is None or not items:
            return report
        plan = plan_additions(items)
        use_ask = False
        if plan.blocked or plan.ask:
            use_ask = self._warn_about_plan(plan)
        chosen = [*plan.addable, *(plan.ask if use_ask else ())]
        report.blocked = list(plan.blocked)
        report.declined = [] if use_ask else list(plan.ask)
        if not chosen:
            return report
        records = tuple(getattr(state.build_result, "records", ()) or ())
        profile = p._grid_details_run_profile(state, model_id, records[0]) if records else None
        bank = getattr(profile, "normal_bank", None)
        if bank is None or not bank.ready:
            self._notify(p._t("cell_bank.add_no_bank"))
            return report
        found, report.unreadable = self._read_cells(model_id, chosen, state)
        if report.unreadable:
            self._notify(p._t("bank_norm.unreadable", count=report.unreadable))
        geometry = int(p._grid_tuning_values().get("geometry_sensitivity", 40))
        config = CellErrorConfig(geometry_sensitivity=geometry)
        known = {exemplar_key(view) for view in (*bank.exemplar_views, *bank.operator_views)}
        manual_before = self.manual_payloads(model_id)
        payloads = list(manual_before)
        for item, query in found:
            key = exemplar_key(query.view)
            if key in known:
                report.duplicates += 1
                continue
            known.add(key)
            verdict = bank_verdict(bank, query.view.width, query.view.height, query.descriptor, config)
            cell = ManualCell(
                cell_id=uuid.uuid4().hex[:12],
                view=query.view,
                descriptor=query.descriptor,
                size_normal=bool(item.verdict.size_normal),
                flagged=str(verdict or ""),
                added=date.today().isoformat(),
            )
            payloads.append(cell.to_payload())
            report.added += 1
            if item.verdict.code == CODE_DEBRIS:
                report.debris_added += 1
        if not report.added:
            if report.duplicates:
                self._notify(p._t("bank_norm.duplicates", count=report.duplicates))
            return report
        edit = self.remember(model_id, KIND_ADD, report.added)
        self._set_manual_payloads(model_id, payloads)
        p._on_manual_cells_changed(model_id)
        if report.debris_added:
            self._notify(p._t("bank_norm.debris_added", count=report.debris_added))
        report.edit = edit
        report.recompute_started = self._start_recompute(edit, model_id)
        return report

    # --- Taking examples out ---------------------------------------------------------------------------------

    def remove_examples(self, model_id: str, entries: Sequence[Any], *, confirm: bool = True) -> bool:
        """Take the chosen examples out of the layer's bank (``entries``: what the bank window lists:
        ``origin``, ``view``, ``cell_id``). Cells added by hand are taken out of the hand-added list,
        every other example is named in the layer's exclusions. True when something was changed."""

        p = self._p
        profile = self.refresh_profile(model_id)
        if profile is None:
            state = p._current_tab_state()
            profile = (getattr(state, "grid_inspection_run_profiles", None) or {}).get(model_id) if state is not None else None
        bank = getattr(profile, "normal_bank", None)
        manual_ids = {str(entry.cell_id) for entry in entries if getattr(entry, "cell_id", "")}
        keys = {exemplar_key(entry.view) for entry in entries if not getattr(entry, "cell_id", "")}
        count = len(manual_ids) + len(keys)
        if not count:
            return False
        total = int(bank.exemplar_count) if bank is not None and bank.ready else 0
        left = examples_left(bank, {exemplar_key(entry.view) for entry in entries}) if total else 0
        if total:
            # Examples with the very same pixels (one frame, one size) go together: the key is their look.
            count = max(count, total - left)
        if confirm:
            t = p._t
            text = t("bank_remove.confirm", count=count, left=left, total=total)
            if total and left < THIN_BANK_EXAMPLES:
                text += "\n\n" + t("bank_remove.thin", minimum=THIN_BANK_EXAMPLES)
            if total and left == 0:
                text += "\n\n" + t("bank_remove.empty")
            text += "\n\n" + t("bank_remove.recompute")
            if not self._confirm(t("bank_remove.title"), text, yes=t("bank_remove.yes")):
                return False
        manual_before = self.manual_payloads(model_id)
        excluded_before = list(self.excluded_keys(model_id))
        self.remember(model_id, KIND_REMOVE, count)
        if manual_ids:
            self._set_manual_payloads(model_id, [cell for cell in manual_before if str(cell.get("id")) not in manual_ids])
        if keys:
            self._set_excluded(model_id, [*excluded_before, *keys])
        p._on_manual_cells_changed(model_id)
        return True

    # --- Undo ----------------------------------------------------------------------------------------------

    def can_undo(self, model_id: str | None = None) -> bool:
        return self.history.peek(model_id) is not None

    def undo(self, model_id: str | None = None) -> bool:
        """Take back the last addition to the norm or removal of examples (of this layer, when given)."""

        edit, newer = self.history.pop_with_newer(model_id)
        if edit is None:
            return False
        self.cancel_recompute()
        self._set_manual_payloads(edit.model_id, edit.manual_before)
        self._set_excluded(edit.model_id, edit.excluded_before)
        self._p._on_manual_cells_changed(edit.model_id)
        state = self._p._current_tab_state()
        if edit.saved_results is not None and state is not None:
            by_model = getattr(state, "grid_inspection_payloads_by_model", None)
            by_pair = getattr(state, "grid_inspection_payloads_by_pair", None)
            if isinstance(by_model, dict) and isinstance(by_pair, dict):
                stale_pairs: set[str] = set()
                for key in edit.saved_results.pairs:
                    parsed = parse_pair_key(key)
                    for other in newer:
                        if other.model_id == edit.model_id:
                            continue
                        other_pairs = other.saved_results.pairs if other.saved_results is not None else ()
                        if key in other_pairs or (parsed is not None and other.model_id in parsed):
                            stale_pairs.add(key)
                            break
                restore_saved(by_model, by_pair, edit.saved_results, skip_pairs=stale_pairs)
                pair_filtered = getattr(state, "grid_inspection_pair_filtered", None)
                if isinstance(pair_filtered, dict):
                    for key in edit.saved_results.pairs:
                        if key not in stale_pairs:
                            pair_filtered.pop(key, None)
                if stale_pairs:
                    for other in newer:
                        if other.saved_results is not None:
                            for key in stale_pairs:
                                other.saved_results.pairs.pop(key, None)
                    self.fast_layers.pop(edit.model_id, None)
                    for key in stale_pairs:
                        parsed = parse_pair_key(key)
                        if parsed is not None:
                            for member in parsed:
                                self.fast_layers.pop(member, None)
                    self.needs_full_rerun = True
                else:
                    self._dec(edit.model_id)
                self._show_results(state)
        self._p._sync_action_buttons()
        return True

    def _dec(self, model_id: str) -> None:
        self.fast_layers[model_id] = max(0, self.fast_layers.get(model_id, 0) - 1)
        if not self.fast_layers[model_id]:
            self.fast_layers.pop(model_id, None)

    def _show_results(self, state) -> None:
        self._p._apply_grid_inspection_active_layer_view(state, streaming=False)
        self._p._refresh_pair_matrix()
        self._p._update_grid_calibration_status()

    # --- Quick recalculation --------------------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def cancel_recompute(self) -> None:
        self._generation += 1
        worker = self._worker
        if worker is not None:
            worker.request_cancel()

    def on_full_run_started(self) -> None:
        """A full run replaces every result: a quick recalculation in progress is dropped and what the
        history saved of the old results is no longer worth putting back."""

        self.cancel_recompute()
        self.history.drop_results()
        self.fast_layers.clear()
        self.needs_full_rerun = False
        self._run_inputs = {
            str(self._p._model_id_for_folder_item(item)): self._edit_inputs(item)
            for item in (self._p.folder_list.item(row) for row in range(self._p.folder_list.count()))
        }

    @staticmethod
    def _edit_inputs(item) -> tuple:
        value = item.data(FOLDER_BANK_FILE_ROLE)
        file_part = (str(value.get("path") or ""), str(value.get("bank_id") or "")) if isinstance(value, dict) else ("", "")
        return tuple(sorted(str(key) for key in (item.data(FOLDER_BANK_EXCLUDED_ROLE) or ()))), file_part

    def refresh_run_signature(self, state, model_id: str) -> None:
        """The run's bank of a layer is ready: its part of the run's signature is counted again against
        this bank (exclusions the new bank does not hold do not count), so «Recompute» does not turn
        yellow right after a full run. A layer edited since the run started keeps the old part."""

        model_id = str(model_id)
        item = self._item(model_id)
        stored = tuple(getattr(state, "grid_inspection_markup_signature", ()) or ())
        if item is None or not stored or self._run_inputs.get(model_id) != self._edit_inputs(item):
            return
        fresh = {str(entry[0]): entry for entry in self._p._grid_markup_signature()}
        entry = fresh.get(model_id)
        if entry is None:
            return
        state.grid_inspection_markup_signature = tuple(
            entry if str(old[0]) == model_id and tuple(old[:3]) == tuple(entry[:3]) else old for old in stored
        )

    def status_suffix(self) -> str:
        if not self.fast_layers:
            return ""
        return " " + self._p._t("bank_norm.fast_note")

    def _can_recompute(self, state, model_id: str) -> bool:
        if state is None or self._p._worker_thread is not None:
            return False
        if str(getattr(state, "grid_inspection_algorithm_version", "") or "") != GRID_DAMAGE_ALGORITHM_VERSION:
            return False
        if not dict(getattr(state, "grid_inspection_config_payload", {}) or {}):
            return False
        layers = (getattr(state, "grid_inspection_payloads_by_model", {}) or {}).get(model_id) or {}
        return any(layers.values())

    def _start_recompute(self, edit: BankEdit, model_id: str) -> bool:
        p = self._p
        state = p._current_tab_state()
        self.cancel_recompute()
        if not self._can_recompute(state, model_id):
            return False
        by_model = state.grid_inspection_payloads_by_model
        by_pair = getattr(state, "grid_inspection_payloads_by_pair", None) or {}
        excluded = p._excluded_record_keys_for_state(state)
        records = tuple(
            record for record in (state.build_result.records or ()) if str(getattr(record, "key", "") or "") not in excluded
        )
        run_payload = dict(state.grid_inspection_config_payload)
        config = p._grid_damage_config_from_payload(run_payload)
        profiles = dict(getattr(state, "grid_inspection_run_profiles", None) or {})
        partners: set[str] = set()
        old_pairs: dict[str, dict] = {}
        for key, frames in by_pair.items():
            parsed = parse_pair_key(key)
            if parsed is not None and model_id in parsed:
                old_pairs[str(key)] = dict(frames or {})
                partners.update(parsed)
        other_results = {}
        for partner in partners - {model_id}:
            layers = by_model.get(partner) or {}
            results = dict(layers.get("binary") or layers.get("confidence") or {})
            if results:
                other_results[partner] = results
        requested = p._normalize_grid_layers(run_payload.get("requested_layers"))
        worker = BankRecomputeWorker(
            records,
            model_id,
            config,
            profiles=profiles,
            old_layers={layer: dict(frames) for layer, frames in (by_model.get(model_id) or {}).items()},
            old_pairs=old_pairs,
            other_results=other_results,
            requested_layers=tuple(requested),
            performance_config=p._view.performance_config,
        )
        thread = QThread()
        worker.moveToThread(thread)
        generation = self._generation
        self._worker, self._thread = worker, thread
        thread.started.connect(worker.run)
        worker.finished.connect(lambda outcome, g=generation, e=edit, s=state, m=model_id: self._on_recomputed(outcome, g, e, s, m))
        worker.failed.connect(lambda message, g=generation: self._on_recompute_failed(message, g))
        worker.cancelled.connect(lambda g=generation: self._on_recompute_failed("", g))
        worker.progress.connect(lambda current, total, key: p._show_progress_bar(visible=True, current=current, total=total, key=key, format_text=p._t("bank_norm.recomputing")))
        for signal in (worker.finished, worker.failed, worker.cancelled):
            signal.connect(thread.quit)
        thread.finished.connect(lambda t=thread, w=worker: self._thread_done(t, w))
        p._show_progress_bar(visible=True, format_text=p._t("bank_norm.recomputing"))
        thread.start()
        return True

    def _thread_done(self, thread: QThread, worker: BankRecomputeWorker) -> None:
        worker.deleteLater()
        thread.deleteLater()
        self._retired.discard(thread)
        if self._thread is thread:
            self._thread, self._worker = None, None
            self._p._show_progress_bar(visible=False)

    def _on_recompute_failed(self, message: str, generation: int) -> None:
        if generation == self._generation and message:
            QMessageBox.warning(self._p._view, self._p._t("dialog.warning_title"), self._p._t("bank_norm.recompute_failed", error=message))
        self.recomputeFinished.emit(None)

    def _on_recomputed(self, outcome: RecomputeOutcome, generation: int, edit: BankEdit, state, model_id: str) -> None:
        if generation != self._generation or state.widget not in self._p._tab_states:
            self.recomputeFinished.emit(None)
            return
        by_model = state.grid_inspection_payloads_by_model
        by_pair = state.grid_inspection_payloads_by_pair
        edit.saved_results = apply_outcome(by_model, by_pair, outcome)
        for key in outcome.pairs:
            state.grid_inspection_pair_filtered.pop(key, None)
        self.fast_layers[model_id] = self.fast_layers.get(model_id, 0) + 1
        self.last_recompute = outcome
        self._show_results(state)
        self.recomputeFinished.emit(outcome)

    def shutdown(self) -> None:
        self.cancel_recompute()
        thread = self._thread
        if thread is not None:
            thread.quit()
            thread.wait(60000)

    # --- Bank file -------------------------------------------------------------------------------------------

    def default_file_dir(self) -> str:
        """Beside the project, else beside the layer's folder."""

        project = getattr(self._p, "_project_controller", None)
        state = self._p._current_tab_state()
        folder = None
        if project is not None and state is not None:
            folder = getattr(project, "_folders", {}).get(state.widget)
        if folder is not None:
            return str(Path(folder).parent)
        item = self._p.folder_list.item(0) if self._p.folder_list.count() else None
        return str(Path(str(item.data(Qt.ItemDataRole.UserRole) or "")).parent) if item is not None else str(Path.home())

    def bank_of_layer(self, model_id: str):
        state = self._p._current_tab_state()
        profile = (getattr(state, "grid_inspection_run_profiles", None) or {}).get(model_id) if state is not None else None
        bank = getattr(profile, "normal_bank", None)
        return bank if bank is not None and bank.ready else None

    def save_file(self, model_id: str, path: str | None = None) -> str:
        """Write the layer's bank (with the edits) to a file; the path, empty when nothing was saved."""

        p = self._p
        bank = self.bank_of_layer(model_id)
        if bank is None:
            self._notify(p._t("bank_file.no_bank"))
            return ""
        if path is None:
            item = self._item(model_id)
            label = str(item.data(FOLDER_LABEL_ROLE) or model_id) if item is not None else model_id
            path, _filter = QFileDialog.getSaveFileName(
                p._view,
                p._t("bank_file.save_title"),
                str(Path(self.default_file_dir()) / f"{label}.cell_bank.json"),
                "Karakal bank (*.json)",
            )
        if not path:
            return ""
        item = self._item(model_id)
        label = str(item.data(FOLDER_LABEL_ROLE) or model_id) if item is not None else model_id
        try:
            saved = bank_io.save_bank_file(path, bank, layer_name=label)
        except OSError as error:
            QMessageBox.warning(p._view, p._t("dialog.warning_title"), p._t("bank_file.save_failed", error=str(error)))
            return ""
        return str(saved)

    def attach_file(self, model_id: str, path: str | None = None) -> bool:
        """Use the bank of a file for the layer. A bank of another cell size is only taken after the
        operator confirms the numbers. The layer needs a full recalculation (the button turns yellow)."""

        p = self._p
        if path is None:
            path, _filter = QFileDialog.getOpenFileName(
                p._view, p._t("bank_file.open_title"), self.default_file_dir(), "Karakal bank (*.json)"
            )
        if not path:
            return False
        try:
            loaded = bank_io.load_bank_file(path)
        except bank_io.BankFileError as error:
            self._notify(self._file_error_text(error, path))
            return False
        diffs = bank_io.compare_cells(self.bank_of_layer(model_id), loaded.bank)
        if bank_io.exceeds_tolerance(diffs):
            t = p._t
            lines = [
                t(
                    "bank_file.diff_line",
                    name=t("bank_file.size." + diff.name),
                    ours=f"{diff.layer_value:.1f}",
                    theirs=f"{diff.file_value:.1f}",
                    percent=f"{diff.percent:.0f}",
                    mark=t("bank_file.diff_over") if diff.exceeds else "",
                )
                for diff in diffs
            ]
            text = t("bank_file.diff", tolerance=f"{100 * bank_io.CELL_SIZE_TOLERANCE:.0f}") + "\n\n" + "\n".join(lines)
            if not self._confirm(t("bank_file.diff_title"), text, yes=t("bank_file.attach_anyway")):
                return False
        self._files[str(path)] = (Path(path).stat().st_mtime, loaded)
        self._unavailable_errors.pop(model_id, None)
        self.history.clear(model_id)
        self._set_file(model_id, str(path), loaded.bank_id)
        # Examples taken out of the old bank do not name examples of this one.
        self._set_excluded(model_id, [])
        self._refresh_after_file_change(model_id, loaded.bank)
        return True

    def detach_file(self, model_id: str) -> bool:
        if not self.file_info(model_id)[0]:
            return False
        was_unavailable = self.is_file_unavailable(model_id)
        self._unavailable_errors.pop(model_id, None)
        self.history.clear(model_id)
        self._set_file(model_id)
        state = self._p._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        if isinstance(profiles, dict) and not was_unavailable:
            # The layer's own bank is made again, from its masks (or from the cache of banks).
            profiles.pop(model_id, None)
        self._refresh_after_file_change(model_id, None)
        return True

    def _refresh_after_file_change(self, model_id: str, bank) -> None:
        p = self._p
        if bank is not None:
            self.refresh_profile_with_bank(model_id, bank)
        p._on_manual_cells_changed(model_id, rebuild_dialog=True)

    def refresh_profile_with_bank(self, model_id: str, bank) -> None:
        state = self._p._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        if not isinstance(profiles, dict):
            return
        profile = profiles.get(model_id)
        profiles[model_id] = with_bank_edits(
            profile, self._p._folder_manual_cells(model_id), self.excluded_keys(model_id), bank, frame_id=f"file:{model_id}"
        )


__all__ = ["BankController", "NormReport", "THIN_BANK_EXAMPLES", "finding_flags", "item_from_cell"]
