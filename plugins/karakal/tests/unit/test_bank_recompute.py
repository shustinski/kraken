"""Quick recalculation after cells were added to the bank as normal: the same results as a full
recalculation, and only the frames and objects the addition concerns change."""

from __future__ import annotations

from copy import copy
from pathlib import Path

import pytest

from karakal.core import error_classes as ec
from karakal.core.bank_edit import exemplar_key
from karakal.core.bank_recompute import (
    BankRecomputeWorker,
    SavedResults,
    apply_outcome,
    frames_with_findings,
    restore_saved,
)
from karakal.core.domain import FrameRecord
from karakal.core.grid_anomaly import (
    GRID_DAMAGE_REASON_TYPES,
    GridDamageAnalysisConfig,
    estimate_run_normal_profile,
    with_bank_edits,
)
from karakal.core.image_io import _grayscale_array_to_qimage
from karakal.core.normal_bank import ManualCell, cell_at, exemplar_view, shape_descriptor
from karakal.core.cell_components import extract_components
from karakal.core.pair_conflict import PAIR_CONFLICT_LAYER, pair_key
from karakal.core.synthetic_masks import normal_frame, synthetic_frame
from karakal.core.workers import MultiModelGridInspectionWorker

DEFECTS = {"bite": 2, "cut_corner": 1, "wrong_size": 1}


def _save(folder: Path, name: str, mask) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    assert _grayscale_array_to_qimage((mask > 0).astype("uint8") * 255).save(str(path))
    return path


def _config(sparse: bool = True) -> GridDamageAnalysisConfig:
    types = tuple(
        item for item in GRID_DAMAGE_REASON_TYPES if item != "conductor_zone" and (sparse or item != "sparse_cell")
    )
    return GridDamageAnalysisConfig(scoring_mode="calibrated", enabled_reason_types=types).normalized()


def _profile(tmp_path: Path, config):
    paths = [str(_save(tmp_path / "run", f"n{seed}.png", normal_frame(seed=seed).mask)) for seed in range(100, 104)]
    profile = estimate_run_normal_profile(paths, config=config)
    assert profile is not None and profile.normal_bank.ready
    return profile


def _records(tmp_path: Path) -> tuple[FrameRecord, ...]:
    records = []
    for index in range(6):
        name = f"F_{index:04d}.png"
        # Frames 4 and 5 have no defects at all: nothing to recompute there.
        kinds = DEFECTS if index < 4 else {}
        ones = _save(tmp_path / "o", name, synthetic_frame(kinds, seed=300 + index).mask)
        zeros = _save(tmp_path / "z", name, synthetic_frame({}, seed=400 + index).mask)
        records.append(FrameRecord(name, name, model_mask_paths={"o": str(ones), "z": str(zeros)}))
    return tuple(records)


def _run(records, config, profiles, *, models=("o", "z"), pairs=()):
    worker = MultiModelGridInspectionWorker(
        records, models, config, reference_profiles=profiles, conflict_pairs=pairs, use_cache=False
    )
    finished: list[dict] = []
    failed: list[str] = []
    worker.finished.connect(finished.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert not failed, failed
    return finished[0]


def _layers_of(payload: dict, model: str) -> dict[str, dict]:
    layers: dict[str, dict] = {}
    for frame, by_layer in (payload.get(model) or {}).items():
        for layer, result in by_layer.items():
            if result is not None:
                layers.setdefault(str(layer), {})[str(frame)] = result
    return layers


def _pairs_of(payload: dict, key: str) -> dict[str, dict]:
    return {
        str(frame): by_layer[PAIR_CONFLICT_LAYER]
        for frame, by_layer in (payload.get(key) or {}).items()
        if by_layer.get(PAIR_CONFLICT_LAYER) is not None
    }


def _sig(result) -> tuple:
    return tuple(repr(cell) for cell in getattr(result, "per_cell_results", ()) or ())


def _manual_for(path: Path, bbox) -> ManualCell:
    from karakal.core.grid_anomaly import _load_cv2_grayscale_image

    image = _load_cv2_grayscale_image(path)
    components = extract_components(image)
    piece = cell_at(components, tuple(bbox))
    assert piece is not None
    view = exemplar_view(piece, components.labels, path.name)
    return ManualCell(
        cell_id="added", view=view, descriptor=shape_descriptor(piece, components.labels), size_normal=False
    )


def _first_geometry_finding(records, layers):
    for record in records:
        result = layers["binary"].get(str(record.key))
        for cell in getattr(result, "per_cell_results", ()) or ():
            if str(getattr(cell, "status", "")) != "normal" and "broken_geometry" in tuple(
                getattr(cell, "reasons", ()) or ()
            ):
                return record, cell
    return None, None


@pytest.mark.parametrize("sparse", [True, False])
def test_quick_recalculation_gives_the_results_of_a_full_one(tmp_path, sparse) -> None:
    config = _config(sparse)
    profile = _profile(tmp_path, config)
    records = _records(tmp_path)
    key = pair_key("o", "z")
    pairs = ((key, "o", "z"),)
    profiles = {"o": profile, "z": profile}

    before = _run(records, config, profiles, pairs=pairs)
    old_layers = _layers_of(before, "o")
    old_pairs = {key: _pairs_of(before, key)}
    assert frames_with_findings(old_layers["binary"]), "the synthetic layer has findings"
    record, cell = _first_geometry_finding(records, old_layers)
    assert cell is not None, "a geometry finding to add to the norm"

    manual = _manual_for(Path(record.model_mask_paths["o"]), cell.bbox)
    edited = with_bank_edits(profile, (manual,), ())
    assert edited.normal_bank.bank_id != profile.normal_bank.bank_id
    after_profiles = {"o": edited, "z": profile}
    full = _run(records, config, after_profiles, pairs=pairs)
    full_layers, full_pairs = _layers_of(full, "o"), {key: _pairs_of(full, key)}

    worker = BankRecomputeWorker(
        records,
        "o",
        config,
        profiles=after_profiles,
        old_layers=old_layers,
        old_pairs=old_pairs,
        other_results={"z": _layers_of(before, "z")["binary"]},
        use_cache=False,
    )
    outcome = worker.compute()
    assert outcome is not None

    by_model = {"o": {layer: dict(frames) for layer, frames in old_layers.items()}}
    by_pair = {key: dict(old_pairs[key])}
    saved = apply_outcome(by_model, by_pair, outcome)

    # Quick == full on every frame of the layer and of the pair.
    for layer, frames in full_layers.items():
        for frame, result in frames.items():
            assert _sig(by_model["o"][layer][frame]) == _sig(result), (layer, frame)
    for frame, result in full_pairs[key].items():
        assert _sig(by_pair[key].get(frame)) == _sig(result), frame
    assert set(by_pair[key]) == set(full_pairs[key])

    # Only frames that had findings were recalculated; the others are the very old results.
    flagged = frames_with_findings(old_layers["binary"])
    assert set(outcome.layers["binary"]) <= flagged and outcome.layer_frames == len(flagged)
    for frame, result in old_layers["binary"].items():
        if frame not in flagged:
            assert by_model["o"]["binary"][frame] is result
    # The addition took effect: the cell is no longer a finding, and no other frame lost a finding
    # that the full recalculation keeps.
    new_cell = next(
        (c for c in by_model["o"]["binary"][str(record.key)].per_cell_results if tuple(c.bbox) == tuple(cell.bbox)),
        None,
    )
    assert new_cell is None or str(new_cell.status) == "normal"
    assert len(frames_with_findings(by_model["o"]["binary"])) <= len(flagged)

    # Take it back: the old results exactly, with no calculation.
    restore_saved(by_model, by_pair, saved)
    for layer, frames in old_layers.items():
        assert {frame: result for frame, result in by_model["o"][layer].items()} == frames
    assert by_pair[key] == old_pairs[key]


def test_findings_change_only_where_the_added_cell_looks_like_them(tmp_path) -> None:
    """A cell added as normal never makes a normal cell a finding, and a finding of another shape stays."""

    config = _config(False)
    profile = _profile(tmp_path, config)
    records = _records(tmp_path)
    profiles = {"o": profile, "z": profile}
    before = _run(records, config, profiles, models=("o",))
    old = _layers_of(before, "o")["binary"]
    record, cell = _first_geometry_finding(records, {"binary": old})
    manual = _manual_for(Path(record.model_mask_paths["o"]), cell.bbox)
    after = _run(records, config, {"o": with_bank_edits(profile, (manual,), ()), "z": profile}, models=("o",))
    new = _layers_of(after, "o")["binary"]
    kept = lost = 0
    for frame, result in old.items():
        before_cells = {tuple(c.bbox): str(c.status) for c in result.per_cell_results}
        for c in new[frame].per_cell_results:
            if tuple(c.bbox) in before_cells and before_cells[tuple(c.bbox)] == "normal":
                assert str(c.status) == "normal", "a normal cell became a finding"
        for box, status in before_cells.items():
            now = {tuple(c.bbox): str(c.status) for c in new[frame].per_cell_results}.get(box)
            if status != "normal":
                if now == "normal":
                    lost += 1
                else:
                    kept += 1
    assert lost >= 1 and kept >= 1, (lost, kept)


def test_exemplar_key_of_the_added_cell_is_in_the_new_bank(tmp_path) -> None:
    config = _config(False)
    profile = _profile(tmp_path, config)
    records = _records(tmp_path)
    old = _layers_of(_run(records, config, {"o": profile, "z": profile}, models=("o",)), "o")
    record, cell = _first_geometry_finding(records, old)
    manual = _manual_for(Path(record.model_mask_paths["o"]), cell.bbox)
    edited = with_bank_edits(profile, (manual,), ())
    assert exemplar_key(manual.view) in {exemplar_key(view) for view in edited.normal_bank.operator_views}
    assert isinstance(SavedResults(model_id="o"), SavedResults) and ec.BAD_GEOMETRY


def test_empty_pair_frame_result_removes_stale_frame_and_undo_restores_it(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    config = _config(False)
    profile = _profile(tmp_path, config)
    records = _records(tmp_path)[:2]
    key = pair_key("o", "z")
    f0, f1 = str(records[0].key), str(records[1].key)
    old_finding = SimpleNamespace(per_cell_results=(SimpleNamespace(status="error"),))
    old_layers = {"binary": {f0: old_finding, f1: SimpleNamespace(per_cell_results=())}}
    old_pairs = {key: {f0: old_finding}}

    worker = BankRecomputeWorker(
        records,
        "o",
        config,
        profiles={"o": profile, "z": profile},
        old_layers=old_layers,
        old_pairs=old_pairs,
        other_results={"z": {}},
        use_cache=False,
    )

    def fake_inner(recs, model_ids, pairs, layer_results):
        if model_ids:
            return {"o": {f0: {"binary": SimpleNamespace(per_cell_results=())}}}
        # Pair recompute returns None (empty) for f0.
        return {key: {f0: {PAIR_CONFLICT_LAYER: None}}}

    monkeypatch.setattr(worker, "_run_inner", fake_inner)
    outcome = worker.compute()
    assert outcome is not None
    assert key in outcome.pairs and outcome.pairs[key][f0] is None

    by_model = {"o": {"binary": dict(old_layers["binary"])}}
    by_pair = {key: dict(old_pairs[key])}
    saved = apply_outcome(by_model, by_pair, outcome)
    assert f0 not in by_pair[key], "empty pair frame result must remove the old entry"

    restore_saved(by_model, by_pair, saved)
    assert by_pair[key][f0] is old_finding
