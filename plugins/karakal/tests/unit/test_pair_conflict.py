"""Ones/zeros pairs: a place painted by both networks is an error, measured against its cells."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from kraken_core.analysis_protocol import AnalysisProfileKind
from PyQt6.QtCore import QSettings

from karakal.core import error_classes as ec
from karakal.core import grid_anomaly
from karakal.core.cell_components import extract_components
from karakal.core.cell_error_analysis import CellErrorConfig, layer_piece_classes
from karakal.core.image_io import _grayscale_array_to_qimage
from karakal.core.mask_normalization import binarize_mask
from karakal.core.normal_bank import build_normal_bank
from karakal.core.pair_conflict import (
    CONFLICT_ALGORITHM_VERSION,
    CONFLICT_AREA_FEATURE,
    CONFLICT_REASON,
    CONFLICT_SHARE_FEATURE,
    CONFLICT_SPLIT_FEATURE,
    PAIR_CONFLICT_LAYER,
    ConflictThresholds,
    _cache_key,
    analyze_class_conflict_frame_paths,
    analyze_class_conflict_masks,
    conflict_features,
    filter_class_conflicts,
    pair_key,
    parse_pair_key,
)

needs_cv2 = pytest.mark.skipif(grid_anomaly.cv2 is None, reason="OpenCV required for conflict components")


def _cells(shape=(64, 96), boxes=()) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for x, y, width, height in boxes:
        mask[y : y + height, x : x + width] = True
    return mask


# Ones cells in the left half, zero cells in the right half: 12x30 cells, 4 px gaps.
ONES = ((4, 10, 12, 30), (20, 10, 12, 30))
ZEROS = ((52, 10, 12, 30), (68, 10, 12, 30))


def test_pair_keys_round_trip() -> None:
    key = pair_key("night_a1", "night_b2")
    assert parse_pair_key(key) == ("night_a1", "night_b2")
    assert parse_pair_key("night_a1") is None
    assert parse_pair_key("pair::only") is None


@needs_cv2
def test_separate_ones_and_zeros_cells_have_no_conflict() -> None:
    result = analyze_class_conflict_masks(_cells(boxes=ONES), _cells(boxes=ZEROS), frame_id="clean")
    assert result.per_cell_results == ()
    assert result.damage_score == 0.0


@needs_cv2
def test_neighbours_touching_by_their_edges_are_not_a_conflict() -> None:
    ones = _cells(boxes=((10, 10, 12, 30),))
    zeros = _cells(boxes=((20, 10, 12, 30),))  # 2 px wide common strip along the edge
    result = filter_class_conflicts(
        analyze_class_conflict_masks(ones, zeros, frame_id="touch"), ConflictThresholds()
    )
    assert result.per_cell_results == ()


@needs_cv2
def test_one_cell_painted_by_both_networks_is_a_conflict() -> None:
    ones = _cells(boxes=(*ONES, ZEROS[0]))
    result = filter_class_conflicts(
        analyze_class_conflict_masks(ones, _cells(boxes=ZEROS), frame_id="both"), ConflictThresholds()
    )
    assert len(result.per_cell_results) == 1
    cell = result.per_cell_results[0]
    assert cell.reasons == ("class_conflict",)
    assert cell.status == "broken"
    features = conflict_features(cell)
    assert features[CONFLICT_AREA_FEATURE] == 12 * 30
    assert features[CONFLICT_SHARE_FEATURE] == pytest.approx(1.0)
    assert cell.bbox == ZEROS[0]
    assert len(cell.outline) >= 4
    assert result.damage_score > 0.0


@needs_cv2
def test_thresholds_hide_small_overlaps_without_a_new_run() -> None:
    zeros = _cells(boxes=((40, 10, 20, 40),))  # 800 px zero cell
    ones = _cells(boxes=((57, 10, 20, 40),))  # an equal ones cell overlapping it by 3 x 40 px: 15 %
    raw = analyze_class_conflict_masks(ones, zeros, frame_id="small")
    assert len(raw.per_cell_results) == 1
    assert conflict_features(raw.per_cell_results[0])[CONFLICT_SHARE_FEATURE] == pytest.approx(120 / 800)
    assert filter_class_conflicts(raw, ConflictThresholds(min_cell_share=0.20)).per_cell_results == ()
    assert len(filter_class_conflicts(raw, ConflictThresholds(min_cell_share=0.10)).per_cell_results) == 1
    assert filter_class_conflicts(raw, ConflictThresholds(min_area_px=200)).per_cell_results == ()


def _bank_for(cell_w: int, cell_h: int):
    boxes = [
        (10 + (cell_w + 10) * col, 10 + (cell_h + 12) * row, cell_w, cell_h)
        for row in range(3)
        for col in range(8)
    ]
    shape = (10 + (cell_h + 12) * 3 + 10, 10 + (cell_w + 10) * 8 + 10)
    frame = np.where(_cells(shape=shape, boxes=boxes), np.uint8(255), np.uint8(0))
    built = build_normal_bank([extract_components(frame) for _ in range(4)])
    assert built.ready
    return built


@needs_cv2
def test_debris_of_one_layer_inside_a_cell_of_the_other_is_not_a_conflict() -> None:
    """An 8x8 crumb and a 0.3-cell shard, debris on their layer: a conflict without banks, none with."""

    bank = _bank_for(20, 40)  # 800 px normal cell
    zeros = _cells(shape=(120, 160), boxes=((40, 20, 20, 40),))
    for name, box in (("crumb_8x8", (44, 30, 8, 8)), ("shard_0.3", (42, 26, 15, 16))):
        ones = _cells(shape=(120, 160), boxes=(box,))
        assert layer_piece_classes(ones, bank) == {1: ec.DEBRIS}, name
        assert len(analyze_class_conflict_masks(ones, zeros).per_cell_results) == 1, name
        assert analyze_class_conflict_masks(ones, zeros, ones_bank=bank, zeros_bank=bank).per_cell_results == (), name
    # Crumbs of 2x1 and 2x2 are hidden already by the jitter filter and the display minimum; with a
    # bank they are debris of their layer too (the 2x1 one below the analysis floor).
    for box in ((44, 30, 2, 1), (44, 30, 2, 2)):
        ones = _cells(shape=(120, 160), boxes=(box,))
        assert layer_piece_classes(ones, bank) == {1: ec.DEBRIS}
        assert analyze_class_conflict_masks(ones, zeros, ones_bank=bank, zeros_bank=bank).per_cell_results == ()


@needs_cv2
def test_a_bank_of_one_layer_checks_only_the_pieces_of_that_layer() -> None:
    bank = _bank_for(20, 40)
    cell = _cells(shape=(120, 160), boxes=((40, 20, 20, 40),))
    crumb = _cells(shape=(120, 160), boxes=((44, 30, 8, 8),))
    # The debris is on the layer with the bank: dropped.
    assert analyze_class_conflict_masks(crumb, cell, ones_bank=bank).per_cell_results == ()
    assert analyze_class_conflict_masks(cell, crumb, zeros_bank=bank).per_cell_results == ()
    # The debris is on the layer without a bank: kept as before.
    assert len(analyze_class_conflict_masks(crumb, cell, zeros_bank=bank).per_cell_results) == 1
    assert len(analyze_class_conflict_masks(cell, crumb, ones_bank=bank).per_cell_results) == 1


@needs_cv2
def test_a_cell_cut_by_the_frame_stays_a_conflict_and_a_crumb_at_the_frame_does_not() -> None:
    bank = _bank_for(20, 40)
    zeros = _cells(shape=(120, 160), boxes=((0, 10, 20, 100),))
    ones = _cells(shape=(120, 160), boxes=((0, 20, 10, 40), (0, 80, 4, 4)))
    classes = layer_piece_classes(ones, bank)
    assert sorted(classes.values()) == sorted([ec.OK, ec.DEBRIS])
    result = analyze_class_conflict_masks(ones, zeros, ones_bank=bank, zeros_bank=bank)
    assert [cell.bbox for cell in result.per_cell_results] == [(0, 20, 10, 40)]


@needs_cv2
def test_owners_split_and_ignore_on_their_layer_keep_the_conflict() -> None:
    from karakal.core.synthetic_masks import add_defect, normal_frame

    # A cell drawn in two pieces by the ones network (a split of its layer) under a whole zeros cell.
    bank = build_normal_bank([extract_components(normal_frame(seed=seed).mask) for seed in range(100, 104)])
    frame = add_defect(normal_frame(seed=2), "split", seed=3)
    ones = frame.mask > 0
    classes = layer_piece_classes(frame.mask, bank)
    split_labels = [label for label, value in classes.items() if value == ec.SPLIT]
    assert len(split_labels) >= 2
    labels = extract_components(frame.mask).labels
    ys, xs = np.nonzero(np.isin(labels, split_labels))
    zeros = np.zeros_like(ones)
    zeros[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] = True
    with_banks = analyze_class_conflict_masks(ones, zeros, ones_bank=bank, zeros_bank=bank)
    assert len(with_banks.per_cell_results) == len(analyze_class_conflict_masks(ones, zeros).per_cell_results) >= 2

    # Conductor grain (IGNORE on its layer) under a zeros rectangle: not debris, the conflict stays.
    grain_frame = add_defect(normal_frame(seed=1), "conductor", seed=1)
    grain_bank = build_normal_bank([extract_components(grain_frame.mask)])
    grain_classes = layer_piece_classes(grain_frame.mask, grain_bank)
    grain_components = extract_components(grain_frame.mask)
    ignored = [
        item
        for item in grain_components.components
        if grain_classes.get(item.label) == ec.IGNORE and item.area >= 30 and min(item.width, item.height) >= 4
    ]
    assert ignored, "the synthetic conductor gives grain the layer ignores"
    piece = ignored[0]
    x, y, w, h = piece.bbox
    grain_zeros = np.zeros(grain_frame.mask.shape, dtype=bool)
    grain_zeros[y - 3 : y + h + 3, x - 3 : x + w + 3] = True
    found = analyze_class_conflict_masks(
        grain_frame.mask > 0, grain_zeros, ones_bank=grain_bank, zeros_bank=grain_bank, ones_image=grain_frame.mask
    )
    assert any(
        cell.bbox[0] >= x and cell.bbox[1] >= y and cell.bbox[0] < x + w and cell.bbox[1] < y + h
        for cell in found.per_cell_results
    )


@needs_cv2
def test_the_pair_follows_the_geometry_setting_of_the_layer(tmp_path) -> None:
    """A piece that the strict geometry setting calls debris and the soft one broken geometry: the
    pair agrees with its layer under both, and the setting is part of the cache key."""

    from karakal.core.cell_error_analysis import analyze_cell_errors

    bank = _bank_for(20, 40)
    piece = np.zeros((120, 160), np.uint8)
    grid_anomaly.cv2.ellipse(piece, (80, 60), (8, 9), 0, 0, 360, 255, -1)
    zeros = _cells(shape=(120, 160), boxes=((70, 40, 20, 40),))
    soft, strict = CellErrorConfig(geometry_sensitivity=0), CellErrorConfig(geometry_sensitivity=100)
    for config, expected in ((soft, ec.BAD_GEOMETRY), (strict, ec.DEBRIS)):
        (region,) = analyze_cell_errors(piece, bank, config=config).regions
        assert region.error_class == expected
        found = analyze_class_conflict_masks(piece > 0, zeros, ones_bank=bank, zeros_bank=bank, config=config)
        assert len(found.per_cell_results) == (0 if expected == ec.DEBRIS else 1)

    p1 = _save(tmp_path / "k", "a.png", piece > 0)
    p2 = _save(tmp_path / "k", "b.png", zeros)
    keys = {
        _cache_key(p1, p2, "f", bank, bank, config)
        for config in (soft, strict, CellErrorConfig(merge_sensitivity=80), CellErrorConfig(conductor_zone=False))
    }
    assert len(keys) == 4


@needs_cv2
def test_the_worker_gives_a_pair_the_cell_settings_of_its_layers() -> None:
    from karakal.core.grid_anomaly import GridDamageAnalysisConfig, _cell_error_config
    from karakal.core.workers import MultiModelGridInspectionWorker

    config = GridDamageAnalysisConfig(geometry_sensitivity=12, merge_sensitivity=77)
    key = pair_key("o", "z")
    worker = MultiModelGridInspectionWorker((), (), config, conflict_pairs=((key, "o", "z"),), use_cache=False)
    analyze = worker._pair_analysis(key)
    assert analyze.keywords["config"] == _cell_error_config(config.normalized())
    assert analyze.keywords["config"].geometry_sensitivity == 12
    assert analyze.keywords["config"].merge_sensitivity == 77


@needs_cv2
def test_whole_cell_and_neighbour_overlap_and_merge_remain_conflicts_with_banks() -> None:
    """Whole-cell overlap, 15% neighbour overlap, and a merge/large blob over a cell are all conflicts."""

    bank = _bank_for(20, 40)  # 800 px normal cell
    # 1. Whole cell in both networks -> conflict, share ~= 1.0
    ones_whole = _cells(shape=(120, 160), boxes=((40, 20, 20, 40),))
    zeros_whole = _cells(shape=(120, 160), boxes=((40, 20, 20, 40),))
    (cell,) = analyze_class_conflict_masks(ones_whole, zeros_whole, ones_bank=bank, zeros_bank=bank).per_cell_results
    assert conflict_features(cell)[CONFLICT_SHARE_FEATURE] == pytest.approx(1.0)

    # 2. Neighbour full cells overlapping by 15% -> conflict; display thresholds still hide it
    zeros_nb = _cells(shape=(120, 160), boxes=((40, 20, 20, 40),))
    ones_nb = _cells(shape=(120, 160), boxes=((57, 20, 20, 40),))  # 3x40 = 120 / 800 = 15%
    raw_nb = analyze_class_conflict_masks(ones_nb, zeros_nb, ones_bank=bank, zeros_bank=bank)
    assert len(raw_nb.per_cell_results) == 1
    assert conflict_features(raw_nb.per_cell_results[0])[CONFLICT_SHARE_FEATURE] == pytest.approx(120 / 800)
    assert filter_class_conflicts(raw_nb, ConflictThresholds(min_cell_share=0.20)).per_cell_results == ()
    assert len(filter_class_conflicts(raw_nb, ConflictThresholds(min_cell_share=0.10)).per_cell_results) == 1

    # 3. Merged pair (two cells joined by a bridge) or blob larger than a cell over a zero cell -> conflict (not DEBRIS)
    ones_merged = _cells(shape=(120, 180), boxes=((40, 20, 20, 40), (66, 20, 20, 40), (58, 35, 10, 10)))
    zeros_single = _cells(shape=(120, 180), boxes=((40, 20, 20, 40),))
    assert layer_piece_classes(ones_merged, bank)[1] == ec.MERGE
    merged_res = analyze_class_conflict_masks(ones_merged, zeros_single, ones_bank=bank, zeros_bank=bank)
    assert len(merged_res.per_cell_results) == 1

    ones_large = _cells(shape=(120, 180), boxes=((30, 15, 50, 50),))  # 2500 px > unknown_area * 800
    assert layer_piece_classes(ones_large, bank)[1] == ec.UNKNOWN
    large_res = analyze_class_conflict_masks(ones_large, zeros_single, ones_bank=bank, zeros_bank=bank)
    assert len(large_res.per_cell_results) == 1


def _triangles(x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
    """A 12x30 cell of the array cut along its diagonal: the ones and the zeros triangle."""

    upper, lower = np.zeros((130, 200), bool), np.zeros((130, 200), bool)
    for row in range(30):
        cut = int(round(12 * row / 30))
        upper[y + row, x + cut : x + 12] = True
        lower[y + row, x : x + cut] = True
    return upper, lower


@needs_cv2
def test_a_split_cell_is_a_conflict_only_when_neither_half_is_debris() -> None:
    """Rule of 25.11.2026: halves that are no debris on their layers (broken geometry) are a conflict;
    one half or both debris, or crumbs: no conflict, even when together they make a normal cell."""

    bank = _bank_for(12, 30)  # matches _array_cells()
    x, y, _w, _h = _array_cells()[10]
    ones_halves, zeros_halves = _split_frame({10: ((x, y, 6, 30), (x + 6, y, 6, 30))})
    assert layer_piece_classes(ones_halves, bank)[int(extract_components(ones_halves).labels[y + 5, x + 2])] == ec.BAD_GEOMETRY
    assert layer_piece_classes(zeros_halves, bank)[int(extract_components(zeros_halves).labels[y + 5, x + 8])] == ec.BAD_GEOMETRY
    assert len(_splits(analyze_class_conflict_masks(ones_halves, zeros_halves, ones_bank=bank, zeros_bank=bank))) == 1

    # A 9x30 part plus a 3x30 strip, debris on its layer: together the whole cell, still no conflict.
    ones_part, zeros_strip = _split_frame({10: ((x, y, 9, 30), (x + 9, y, 3, 30))})
    assert layer_piece_classes(zeros_strip, bank)[int(extract_components(zeros_strip).labels[y + 5, x + 10])] == ec.DEBRIS
    assert len(_splits(analyze_class_conflict_masks(ones_part, zeros_strip))) == 1
    assert _splits(analyze_class_conflict_masks(ones_part, zeros_strip, ones_bank=bank, zeros_bank=bank)) == []

    # Both diagonal halves are debris on their layers.
    ones, zeros = _split_frame({})
    ones[y : y + 30, x : x + 12] = zeros[y : y + 30, x : x + 12] = False
    upper, lower = _triangles(x, y)
    ones, zeros = ones | upper, zeros | lower
    labels_ones, labels_zeros = extract_components(ones).labels, extract_components(zeros).labels
    assert layer_piece_classes(ones, bank)[int(labels_ones[y + 5, x + 10])] == ec.DEBRIS
    assert layer_piece_classes(zeros, bank)[int(labels_zeros[y + 25, x + 1])] == ec.DEBRIS
    assert _splits(analyze_class_conflict_masks(ones, zeros, ones_bank=bank, zeros_bank=bank)) == []

    # Two crumbs side by side.
    ones_crumbs, zeros_crumbs = _split_frame({})
    ones_crumbs[100:106, 185:189] = True
    zeros_crumbs[100:106, 190:194] = True
    assert _splits(analyze_class_conflict_masks(ones_crumbs, zeros_crumbs, ones_bank=bank, zeros_bank=bank)) == []


@needs_cv2
def test_two_cells_of_broken_geometry_overlapping_in_one_cell_are_a_conflict() -> None:
    bank = _bank_for(20, 40)
    ones, zeros = np.zeros((120, 160), np.uint8), np.zeros((120, 160), np.uint8)
    grid_anomaly.cv2.ellipse(ones, (80, 60), (8, 9), 0, 0, 360, 255, -1)
    grid_anomaly.cv2.ellipse(zeros, (82, 62), (8, 12), 0, 0, 360, 255, -1)
    assert layer_piece_classes(ones, bank) == {1: ec.BAD_GEOMETRY}
    assert layer_piece_classes(zeros, bank) == {1: ec.BAD_GEOMETRY}
    (cell,) = analyze_class_conflict_masks(ones > 0, zeros > 0, ones_bank=bank, zeros_bank=bank).per_cell_results
    assert CONFLICT_SPLIT_FEATURE not in conflict_features(cell)


@needs_cv2
def test_missing_bank_keeps_legacy_behaviour_and_logs_warning(caplog, tmp_path) -> None:
    """Without a ready bank, old behaviour is preserved: a DEBUG line per frame, a WARNING per pair
    from the worker (not 20 000 lines from the processes)."""

    zeros = _cells(shape=(120, 160), boxes=((40, 20, 20, 40),))
    blob = _cells(shape=(120, 160), boxes=((44, 30, 8, 8),))
    with caplog.at_level(logging.DEBUG, logger="karakal.core.pair_conflict"):
        (cell,) = filter_class_conflicts(
            analyze_class_conflict_masks(blob, zeros, frame_id="no_bank_frame"), ConflictThresholds()
        ).per_cell_results
    assert conflict_features(cell)[CONFLICT_SHARE_FEATURE] == pytest.approx(1.0)
    frame_lines = [rec for rec in caplog.records if "no ready normal bank" in rec.message]
    assert frame_lines and all(rec.levelno == logging.DEBUG for rec in frame_lines)

    # Cache key includes version v5 and both bank_ids
    assert CONFLICT_ALGORITHM_VERSION == "pair_class_conflict.v6"
    bank_a = _bank_for(12, 30)
    bank_b = _bank_for(20, 40)
    p1 = _save(tmp_path / "k", "a.png", zeros)
    p2 = _save(tmp_path / "k", "b.png", blob)
    k1 = _cache_key(p1, p2, "f1", bank_a, bank_b)
    k2 = _cache_key(p1, p2, "f1", bank_b, bank_a)
    assert bank_a.bank_id in k1 and bank_b.bank_id in k1
    assert k1 != k2

    # Worker _pair_analysis also logs a warning and still returns a callable when banks are missing
    from karakal.core.workers import MultiModelGridInspectionWorker

    key = pair_key("o", "z")
    worker = MultiModelGridInspectionWorker((), (), conflict_pairs=((key, "o", "z"),), use_cache=False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="karakal.core.workers"):
        fn = worker._pair_analysis(key)
    assert fn is not None
    assert [rec.levelno for rec in caplog.records if "no ready normal bank" in rec.message] == [logging.WARNING]


def _layer_run(tmp_path: Path, operator_debris: int = 4):
    """The run's config (cell types without the conductor zone, as the program starts) and a bank
    of normal cells from synthetic frames, as the run builds it."""

    from karakal.core.grid_anomaly import GRID_DAMAGE_REASON_TYPES, GridDamageAnalysisConfig, estimate_run_normal_profile
    from karakal.core.synthetic_masks import normal_frame

    config = GridDamageAnalysisConfig(
        scoring_mode="calibrated",
        debris_min_area_px=operator_debris,
        enabled_reason_types=tuple(item for item in GRID_DAMAGE_REASON_TYPES if item != "conductor_zone"),
    ).normalized()
    paths = [str(_save(tmp_path / "run", f"n{seed}.png", normal_frame(seed=seed).mask > 0)) for seed in range(100, 104)]
    profile = estimate_run_normal_profile(paths, config=config)
    assert profile is not None and profile.normal_bank.ready
    return config, profile


def _dirty_frame() -> np.ndarray:
    """Synthetic cells with a split cell, debris, crumbs of 2..30 px (one at the frame edge) and
    cells cut by the right edge of the frame."""

    from karakal.core.synthetic_masks import add_defect, normal_frame

    mask = add_defect(add_defect(normal_frame(seed=5), "split", seed=2), "debris", seed=4).mask.copy()
    for x, y, w, h in ((56, 100, 1, 2), (56, 120, 2, 2), (56, 140, 3, 3), (56, 160, 4, 5), (56, 300, 5, 6), (0, 210, 3, 3)):
        mask[y : y + h, x : x + w] = 255
    return mask


@needs_cv2
@pytest.mark.parametrize("operator_debris", [4, 24])
def test_the_layer_result_tells_the_debris_of_every_piece_like_the_layer_itself(tmp_path, operator_debris) -> None:
    """Every piece of a frame: debris by the layer's finished result exactly when debris by its
    classification, also when the operator's debris size dropped small debris from the result."""

    from karakal.core.grid_anomaly import _cell_error_config, analyze_grid_frame_path
    from karakal.core.pair_conflict import _recorded_debris, layer_verdicts

    config, profile = _layer_run(tmp_path, operator_debris)
    bank, cell_config = profile.normal_bank, _cell_error_config(config)
    frame = _dirty_frame()
    path = tmp_path / "dirty.png"
    assert _grayscale_array_to_qimage(frame).save(str(path))
    result = analyze_grid_frame_path(path, config=config, reference_profile=profile, use_cache=False)
    verdicts = layer_verdicts(result, mask_path=path, min_area_px=max(4, operator_debris), reason_types=config.enabled_reason_types)
    assert verdicts is not None and verdicts.min_area == max(4, operator_debris)
    classes = layer_piece_classes(frame, bank, config=cell_config)
    assert {ec.DEBRIS, ec.SPLIT, ec.OK} <= set(classes.values())
    count, _labels, stats, _centroids = grid_anomaly.cv2.connectedComponentsWithStats(
        binarize_mask(frame, cell_config.normalization).astype(np.uint8), connectivity=8
    )
    said = {label: _recorded_debris(verdicts, stats, label, frame.shape, bank, cell_config) for label in range(1, count)}
    assert said == {label: classes.get(label) == ec.DEBRIS for label in range(1, count)}


@needs_cv2
def test_a_layer_result_that_cannot_tell_debris_is_not_used(tmp_path) -> None:
    from dataclasses import replace

    from karakal.core.grid_anomaly import analyze_grid_frame_path
    from karakal.core.pair_conflict import layer_verdicts

    config, profile = _layer_run(tmp_path)
    path = _save(tmp_path, "cells.png", _dirty_frame() > 0)
    result = analyze_grid_frame_path(path, config=config, reference_profile=profile, use_cache=False)
    types = config.enabled_reason_types
    assert layer_verdicts(result, mask_path=path, min_area_px=4, reason_types=types) is not None
    # Another mask, normal cells left out (a saved project), a broken-cell type switched off,
    # no bank, a conductor zone (pieces in it have no record of their own).
    assert layer_verdicts(result, mask_path=tmp_path / "other.png", min_area_px=4, reason_types=types) is None
    assert layer_verdicts(replace(result, cells_trimmed=True), mask_path=path, min_area_px=4, reason_types=types) is None
    assert layer_verdicts(result, mask_path=path, min_area_px=4, reason_types=("small_artifact", "merged_contour")) is None
    assert layer_verdicts(replace(result, grid_detected=False), mask_path=path, min_area_px=4, reason_types=types) is None
    zone = replace(result.per_cell_results[0], reasons=("conductor_zone",))
    zoned = replace(result, per_cell_results=(*result.per_cell_results, zone))
    assert layer_verdicts(zoned, mask_path=path, min_area_px=4, reason_types=types) is None


@needs_cv2
def test_a_pair_after_its_layers_takes_their_debris_from_their_results(tmp_path, monkeypatch) -> None:
    """In one job the pair reads the layers' results and classifies no layer again; its findings
    are those of a pair that classifies the layers itself."""

    from karakal.core import pair_conflict
    from karakal.core.domain import FrameRecord
    from karakal.core.workers import MultiModelGridInspectionWorker

    config, profile = _layer_run(tmp_path)
    ones = _dirty_frame()
    zeros = np.zeros_like(ones)
    # Zero cells over the crumbs and over a whole ones cell.
    from karakal.core.synthetic_masks import normal_frame

    whole = next(box for box in normal_frame(seed=5).cells if (ones[box[1] : box[1] + box[3], box[0] : box[0] + box[2]] > 0).mean() > 0.95)
    for x, y, w, h in ((50, 95, 18, 40), (50, 150, 18, 40), (50, 290, 18, 40), (0, 200, 18, 40), whole):
        zeros[y : y + h, x : x + w] = 255
    ones_path, zeros_path = _save(tmp_path / "o", "F.png", ones > 0), _save(tmp_path / "z", "F.png", zeros > 0)
    records = (FrameRecord("F.png", "F.png", model_mask_paths={"o": str(ones_path), "z": str(zeros_path)}),)
    key = pair_key("o", "z")
    calls: list[int] = []
    original = pair_conflict.layer_piece_classes

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pair_conflict, "layer_piece_classes", counting)

    def run(model_ids):
        worker = MultiModelGridInspectionWorker(
            records, model_ids, config, reference_profiles={"o": profile, "z": profile},
            conflict_pairs=((key, "o", "z"),), use_cache=False,
        )
        finished: list[dict] = []
        worker.finished.connect(finished.append)
        worker.run()
        return finished[0][key]["F.png"][PAIR_CONFLICT_LAYER]

    with_layers = run(("o", "z"))
    assert calls == [], "the layers of the job are not classified again"
    alone = run(())
    assert calls, "a pair without layer results classifies them itself"
    # The whole result: every finding with its box, area, share, score, outline, reasons and the frame's counts.
    assert with_layers == alone
    assert with_layers.per_cell_results, "the whole ones cell under a zeros cell stays a conflict"
    assert len(alone.per_cell_results) < len(analyze_class_conflict_masks(ones > 0, zeros > 0).per_cell_results)


@needs_cv2
def test_a_network_only_pair_after_its_layers_takes_their_debris_from_their_results(tmp_path, monkeypatch) -> None:
    """«Only one network found it»: in one job the pair reads the layers' results, classifies no
    layer again, and its whole result is that of a pair that classifies the layers itself."""

    from karakal.core import pair_agreement
    from karakal.core.domain import FrameRecord
    from karakal.core.pair_conflict import agreement_key
    from karakal.core.synthetic_masks import normal_frame
    from karakal.core.workers import MultiModelGridInspectionWorker

    config, profile = _layer_run(tmp_path)
    first = _dirty_frame()
    second = first.copy()
    # A whole cell only the first network has, a broken cell and a crumb only the second one has.
    whole = next(box for box in normal_frame(seed=5).cells if (first[box[1] : box[1] + box[3], box[0] : box[0] + box[2]] > 0).mean() > 0.95)
    x, y, w, h = whole
    second[max(0, y - 1) : y + h + 1, max(0, x - 1) : x + w + 1] = 0
    grid_anomaly.cv2.ellipse(second, (x + w // 2, y + h // 2), (max(3, w // 3), max(4, h // 4)), 0, 0, 360, 255, -1)
    second[2:5, 2:5] = 255
    first_path, second_path = _save(tmp_path / "a", "F.png", first > 0), _save(tmp_path / "b", "F.png", second > 0)
    records = (FrameRecord("F.png", "F.png", model_mask_paths={"a": str(first_path), "b": str(second_path)}),)
    key = agreement_key("a", "b")
    calls: list[int] = []
    original = pair_agreement.layer_piece_classes

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pair_agreement, "layer_piece_classes", counting)

    def run(model_ids):
        worker = MultiModelGridInspectionWorker(
            records, model_ids, config, reference_profiles={"a": profile, "b": profile},
            conflict_pairs=((key, "a", "b"),), use_cache=False,
        )
        finished: list[dict] = []
        worker.finished.connect(finished.append)
        worker.run()
        return finished[0][key]["F.png"][PAIR_CONFLICT_LAYER]

    with_layers = run(("a", "b"))
    assert calls == [], "the layers of the job are not classified again"
    alone = run(())
    assert calls, "a pair without layer results classifies them itself"
    assert with_layers == alone
    assert any(tuple(cell.bbox) == tuple(whole) for cell in with_layers.per_cell_results), "the cell only the first network has"


@needs_cv2
def test_conflict_masks_are_binarised_like_the_cell_analysis(tmp_path) -> None:
    """JPEG-like soft edges: the conflict sees the same cells as the layer analysis."""

    ones = np.zeros((64, 96), dtype=np.uint8)
    zeros = np.zeros((64, 96), dtype=np.uint8)
    for x, y, width, height in (*ONES, ZEROS[0]):
        ones[y : y + height, x : x + width] = 230
        ones[y - 1 : y + height + 1, x - 1 : x + width + 1][ones[y - 1 : y + height + 1, x - 1 : x + width + 1] == 0] = 90
    for x, y, width, height in ZEROS:
        zeros[y : y + height, x : x + width] = 220
    ones_path, zeros_path = tmp_path / "ones.png", tmp_path / "zeros.png"
    assert _grayscale_array_to_qimage(ones).save(str(ones_path))
    assert _grayscale_array_to_qimage(zeros).save(str(zeros_path))
    result = analyze_class_conflict_frame_paths(ones_path, zeros_path, frame_id="soft", use_cache=False)
    expected = analyze_class_conflict_masks(binarize_mask(ones), binarize_mask(zeros), frame_id="soft")
    assert [cell.bbox for cell in result.per_cell_results] == [cell.bbox for cell in expected.per_cell_results]
    assert len(filter_class_conflicts(result, ConflictThresholds()).per_cell_results) == 1


# --- worker ---------------------------------------------------------------------


def _save(folder: Path, name: str, mask: np.ndarray) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    assert _grayscale_array_to_qimage(np.where(mask, 255, 0).astype(np.uint8)).save(str(path))
    return path


@needs_cv2
def test_worker_computes_a_pair_after_the_layers_or_alone(tmp_path, qtbot) -> None:
    from karakal.core.domain import FrameRecord
    from karakal.core.workers import MultiModelGridInspectionWorker

    ones_a = _save(tmp_path / "ones", "F_0001.png", _cells(boxes=(*ONES, ZEROS[0])))
    ones_b = _save(tmp_path / "ones", "F_0002.png", _cells(boxes=ONES))
    zeros_a = _save(tmp_path / "zeros", "F_0001.png", _cells(boxes=ZEROS))
    zeros_b = _save(tmp_path / "zeros", "F_0002.png", _cells(boxes=ZEROS))
    records = (
        FrameRecord("F_0001.png", "F_0001.png", model_mask_paths={"o": str(ones_a), "z": str(zeros_a)}),
        FrameRecord("F_0002.png", "F_0002.png", model_mask_paths={"o": str(ones_b), "z": str(zeros_b)}),
        FrameRecord("F_0003.png", "F_0003.png", model_mask_paths={"o": str(ones_b)}),
    )
    key = pair_key("o", "z")
    worker = MultiModelGridInspectionWorker(records, (), conflict_pairs=((key, "o", "z"),), use_cache=False)
    batches: list[dict] = []
    finished: list[dict] = []
    worker.multiModelResultsReady.connect(batches.append)
    worker.finished.connect(finished.append)
    worker.run()
    assert finished, "the pair-only job finishes"
    stored = finished[0][key]
    # Only frames where both networks have a mask take part.
    assert set(stored) == {"F_0001.png", "F_0002.png"}
    assert stored["F_0001.png"][PAIR_CONFLICT_LAYER].per_cell_results
    assert not stored["F_0002.png"][PAIR_CONFLICT_LAYER].per_cell_results
    assert any(key in batch for batch in batches)


# --- in the program -------------------------------------------------------------


def _project(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "src"
    for name in ("F_0001.png", "F_0002.png"):
        _save(source, name, np.zeros((64, 96), dtype=bool))
    _save(tmp_path / "ones", "F_0001.png", _cells(boxes=(*ONES, ZEROS[0])))
    _save(tmp_path / "ones", "F_0002.png", _cells(boxes=ONES))
    _save(tmp_path / "zeros", "F_0001.png", _cells(boxes=ZEROS))
    _save(tmp_path / "zeros", "F_0002.png", _cells(boxes=ZEROS))
    return tmp_path / "ones", tmp_path / "zeros", source


def _widget(tmp_path: Path, qtbot):
    from karakal.app.main_window import KarakalWidget

    widget = KarakalWidget(settings=QSettings(str(tmp_path / "k.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(widget)
    return widget


def test_cell_class_of_a_layer_is_saved_and_makes_a_pair(tmp_path, qtbot) -> None:
    from karakal.ui.ui_constants import FOLDER_CELL_CLASS_ROLE, FOLDER_ORIGINAL_ROLE

    ones, zeros, source = _project(tmp_path)
    widget = _widget(tmp_path, qtbot)
    presenter = widget._presenter
    presenter._on_analysis_profile_changed(AnalysisProfileKind.GRID_DEFECTS.value)
    items = [presenter._append_folder_item(folder, checked=True) for folder in (ones, zeros)]
    for item in items:
        item.setData(FOLDER_ORIGINAL_ROLE, str(source))
    presenter._refresh_folder_rows()
    assert presenter._grid_conflict_pairs() == ()

    presenter._set_folder_item_cell_class(items[0], "ones")
    presenter._set_folder_item_cell_class(items[1], "zeros")
    (pair,) = presenter._grid_conflict_pairs()
    assert (pair.first_id, pair.second_id) == tuple(presenter._model_id_for_folder_item(item) for item in items)
    assert widget.grid_matrix_layer_combo.findData(pair.key) >= 0
    assert pair.key in presenter._grid_pair_buttons
    assert widget.pair_matrix_group.isVisibleTo(widget) or not widget.isVisible()
    row = widget.folder_list.itemWidget(items[0])
    assert row.cell_class_badge.text() == "1"
    assert row.cell_class_combo.currentData() == "ones"
    # Choosing the class in the row stores it.
    widget.folder_list.itemWidget(items[1]).cell_class_combo.setCurrentIndex(0)
    assert presenter._grid_conflict_pairs() == ()
    widget.folder_list.itemWidget(items[1]).cell_class_combo.setCurrentIndex(2)
    assert len(presenter._grid_conflict_pairs()) == 1

    payload = presenter._build_folder_manager_payload()
    assert [entry["cell_class"] for entry in payload["folders"]] == ["ones", "zeros"]

    # Different source photos: different projects, no pair.
    other = tmp_path / "other_src"
    other.mkdir()
    items[1].setData(FOLDER_ORIGINAL_ROLE, str(other))
    assert presenter._grid_conflict_pairs() == ()
    assert items[1].data(FOLDER_CELL_CLASS_ROLE) == "zeros"


@needs_cv2
def test_a_pair_is_computed_with_the_layers_shown_in_the_matrix_and_marked_on_its_layers(tmp_path, qtbot) -> None:
    from karakal.core.analytics import collect_frame_records
    from karakal.core.domain import BuildOptions
    from karakal.ui.ui_constants import FOLDER_ORIGINAL_ROLE

    ones, zeros, source = _project(tmp_path)
    widget = _widget(tmp_path, qtbot)
    presenter = widget._presenter
    presenter._on_analysis_profile_changed(AnalysisProfileKind.GRID_DEFECTS.value)
    items = [presenter._append_folder_item(folder, checked=True) for folder in (ones, zeros)]
    for item in items:
        item.setData(FOLDER_ORIGINAL_ROLE, str(source))
    presenter._refresh_folder_rows()
    presenter._set_folder_item_cell_class(items[0], "ones")
    presenter._set_folder_item_cell_class(items[1], "zeros")
    (pair,) = presenter._grid_conflict_pairs()

    presenter._on_build_finished(collect_frame_records(presenter._checked_model_specs(), BuildOptions(union_layer_frames=True)))
    qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    state = presenter._current_tab_state()
    if not state.grid_inspection_payloads_by_pair:
        presenter._start_compute_grid_inspection(state)
        qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    assert set(state.grid_inspection_payloads_by_pair[pair.key]) == {"F_0001.png", "F_0002.png"}

    # The ones layer is shown: its own result plus the conflict, named after the zeros network.
    widget.folder_list.setCurrentItem(items[0])
    assert presenter._grid_inspection_matrix_selection(state) == pair.first_id
    entries = [entry for entry in presenter._iter_grid_inspection_error_payloads(state) if entry["error_type"] == "class_conflict"]
    assert [entry["record_key"] for entry in entries] == ["F_0001.png"]
    assert entries[0]["feature_cluster_label"] == presenter._t("pairs.conflict_with", name=pair.second_name)

    # The pair is shown: its frames are coloured by conflicts; no layer row keeps the frame.
    presenter._select_grid_pair(pair.key)
    assert presenter._grid_inspection_matrix_selection(state) == pair.key
    assert widget.folder_list.currentItem() is None
    assert presenter._grid_pair_buttons[pair.key].property("selected") is True
    assert presenter._grid_pair_conflict_frame_count(state, pair) == 1
    shown = state.grid_inspection_payload_by_key
    assert shown["F_0001.png"].per_cell_results and not shown["F_0002.png"].per_cell_results
    assert shown["F_0001.png"].damage_score > shown["F_0002.png"].damage_score
    record = next(record for record in state.build_result.records if record.key == "F_0001.png")
    assert presenter._reusable_grid_matrix_result(state, record) is shown["F_0001.png"]

    # Thresholds are applied on display: no new run.
    widget.grid_conflict_min_area_spin.setValue(2000)
    assert presenter._worker_thread is None
    assert not state.grid_inspection_payload_by_key["F_0001.png"].per_cell_results
    assert presenter._grid_pair_conflict_frame_count(state, pair) == 0
    widget.grid_conflict_min_area_spin.setValue(6)
    assert state.grid_inspection_payload_by_key["F_0001.png"].per_cell_results

    # Back to a layer by its row.
    widget.folder_list.setCurrentItem(items[1])
    assert presenter._grid_inspection_matrix_selection(state) == pair.second_id
    assert presenter._grid_pair_buttons[pair.key].property("selected") is False


@needs_cv2
def test_cells_marked_after_the_run_get_a_pass_of_their_own(tmp_path, qtbot, monkeypatch) -> None:
    from karakal.app import presenter as presenter_module
    from karakal.core.analytics import collect_frame_records
    from karakal.core.domain import BuildOptions
    from karakal.ui.ui_constants import FOLDER_ORIGINAL_ROLE

    profiles_given: list[dict] = []
    original_worker = presenter_module.MultiModelGridInspectionWorker

    class RecordingWorker(original_worker):
        def __init__(self, *args, **kwargs):
            profiles_given.append(dict(kwargs.get("reference_profiles") or {}))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(presenter_module, "MultiModelGridInspectionWorker", RecordingWorker)
    ones, zeros, source = _project(tmp_path)
    widget = _widget(tmp_path, qtbot)
    presenter = widget._presenter
    presenter._on_analysis_profile_changed(AnalysisProfileKind.GRID_DEFECTS.value)
    items = [presenter._append_folder_item(folder, checked=True) for folder in (ones, zeros)]
    for item in items:
        item.setData(FOLDER_ORIGINAL_ROLE, str(source))
    presenter._refresh_folder_rows()
    presenter._on_build_finished(collect_frame_records(presenter._checked_model_specs(), BuildOptions(union_layer_frames=True)))
    qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    state = presenter._current_tab_state()
    if not state.grid_inspection_payloads_by_model:
        presenter._start_compute_grid_inspection(state)
        qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    layers_before = {model: dict(layers) for model, layers in state.grid_inspection_payloads_by_model.items()}
    assert not state.grid_inspection_payloads_by_pair

    presenter._set_folder_item_cell_class(items[0], "ones")
    presenter._set_folder_item_cell_class(items[1], "zeros")
    (pair,) = presenter._grid_conflict_pairs()
    profiles_given.clear()
    presenter._select_grid_pair(pair.key)
    qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    # The pass of a ones/zeros pair gets the profiles (banks) of both its layers for the debris check.
    assert len(profiles_given) == 1 and set(profiles_given[0]) == {pair.first_id, pair.second_id}
    assert state.grid_inspection_payloads_by_model == layers_before, "the layers are not analysed again"
    assert presenter._grid_pair_conflict_frame_count(state, pair) == 1
    assert state.grid_inspection_payload_by_key["F_0001.png"].per_cell_results


@needs_cv2
def test_a_pass_of_a_pair_judges_with_the_settings_and_banks_of_the_run(tmp_path, qtbot, monkeypatch) -> None:
    """Geometry moved after the run: the pair's own pass still judges pieces with the run's
    settings, its banks and its layer results, as the layers show them."""

    from karakal.app import presenter as presenter_module
    from karakal.core.analytics import collect_frame_records
    from karakal.core.domain import BuildOptions
    from karakal.core.grid_anomaly import _cell_error_config
    from karakal.ui.ui_constants import FOLDER_ORIGINAL_ROLE

    workers: list = []
    original_worker = presenter_module.MultiModelGridInspectionWorker

    class RecordingWorker(original_worker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            workers.append((self, dict(kwargs.get("reference_profiles") or {}), dict(kwargs.get("layer_results") or {})))

    monkeypatch.setattr(presenter_module, "MultiModelGridInspectionWorker", RecordingWorker)
    ones, zeros, source = _project(tmp_path)
    widget = _widget(tmp_path, qtbot)
    presenter = widget._presenter
    presenter._on_analysis_profile_changed(AnalysisProfileKind.GRID_DEFECTS.value)
    items = [presenter._append_folder_item(folder, checked=True) for folder in (ones, zeros)]
    for item in items:
        item.setData(FOLDER_ORIGINAL_ROLE, str(source))
    presenter._refresh_folder_rows()
    presenter._on_build_finished(collect_frame_records(presenter._checked_model_specs(), BuildOptions(union_layer_frames=True)))
    qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    state = presenter._current_tab_state()
    if not state.grid_inspection_payloads_by_model:
        presenter._start_compute_grid_inspection(state)
        qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    run_payload = dict(state.grid_inspection_config_payload)
    run_geometry = int(run_payload["geometry_sensitivity"])
    presenter._on_grid_tuning_confirmed({**presenter._grid_tuning_values(), "geometry_sensitivity": (run_geometry + 50) % 100})
    assert int(presenter._grid_inspection_config_payload()["geometry_sensitivity"]) != run_geometry

    presenter._set_folder_item_cell_class(items[0], "ones")
    presenter._set_folder_item_cell_class(items[1], "zeros")
    (pair,) = presenter._grid_conflict_pairs()
    workers.clear()
    presenter._select_grid_pair(pair.key)
    qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
    ((worker, profiles, layer_results),) = workers
    run_config = presenter._grid_damage_config_from_payload(run_payload)
    assert worker._pair_cell_config() == _cell_error_config(run_config)
    assert worker._pair_cell_config().geometry_sensitivity == run_geometry
    for model_id in (pair.first_id, pair.second_id):
        assert profiles[model_id] is state.grid_inspection_run_profiles[model_id], "the bank of the run, not a new one"
        assert set(layer_results[model_id]) == {"F_0001.png", "F_0002.png"}

    # Layer results that may not match the pair's judgement are not given: results of another
    # algorithm version (an old project), or a run whose settings are not stored (the pair then
    # takes the current sliders, and says so).
    def pass_again() -> dict:
        workers.clear()
        presenter._start_grid_pair_conflict_pass(state, (pair,))
        qtbot.waitUntil(lambda: presenter._worker_thread is None, timeout=60000)
        ((_worker, _profiles, given),) = workers
        return given

    version = state.grid_inspection_algorithm_version
    state.grid_inspection_algorithm_version = "grid_damage.old"
    assert pass_again() == {}
    state.grid_inspection_algorithm_version = version
    state.grid_inspection_config_payload = {}
    # The app logger does not propagate (core.diagnostics): its lines are taken where they are written.
    said: list[str] = []
    monkeypatch.setattr(presenter_module._LOGGER, "info", lambda message, *args: said.append(message % args))
    assert pass_again() == {}
    assert any("settings are not stored" in line for line in said)


# A small array: 3 rows x 9 columns of 12x30 cells, 8 px apart across, 10 px apart down.
def _array_cells() -> list[tuple[int, int, int, int]]:
    return [(4 + 20 * col, 6 + 40 * row, 12, 30) for row in range(3) for col in range(9)]


def _split_frame(halves: dict[int, tuple[tuple[int, int, int, int], tuple[int, int, int, int]]]):
    """Ones and zeros masks of the array, cells alternating by class; a cell of `halves` is drawn
    as (its ones part, its zeros part) instead."""

    ones, zeros = [], []
    for index, box in enumerate(_array_cells()):
        if index in halves:
            ones.append(halves[index][0])
            zeros.append(halves[index][1])
        else:
            (ones if index % 2 else zeros).append(box)
    return _cells((130, 200), ones), _cells((130, 200), zeros)


def _splits(result) -> list:
    return [cell for cell in result.per_cell_results if conflict_features(cell).get(CONFLICT_SPLIT_FEATURE) == 1.0]


@needs_cv2
def test_a_cell_split_between_the_networks_is_a_conflict_without_any_overlap() -> None:
    x, y, _w, _h = _array_cells()[10]
    ones, zeros = _split_frame({10: ((x, y, 6, 30), (x + 6, y, 6, 30))})
    assert not np.any(ones & zeros)
    result = analyze_class_conflict_masks(ones, zeros, frame_id="split")
    (cell,) = result.per_cell_results
    features = conflict_features(cell)
    assert features[CONFLICT_SPLIT_FEATURE] == 1.0
    assert cell.bbox == (x, y, 12, 30) and CONFLICT_REASON in cell.reasons
    assert features[CONFLICT_AREA_FEATURE] == 180 and features[CONFLICT_SHARE_FEATURE] == pytest.approx(0.5)
    # The usual thresholds keep it.
    assert filter_class_conflicts(result, ConflictThresholds()).per_cell_results


@needs_cv2
def test_a_split_with_a_small_gap_or_a_hairline_overlap_is_found_once() -> None:
    x, y, _w, _h = _array_cells()[13]
    ones, zeros = _split_frame({13: ((x, y, 5, 30), (x + 7, y, 5, 30))})  # 2 px apart
    assert len(_splits(analyze_class_conflict_masks(ones, zeros))) == 1
    ones, zeros = _split_frame({13: ((x, y, 7, 30), (x + 6, y, 6, 30))})  # one column painted by both
    result = analyze_class_conflict_masks(ones, zeros)
    assert len(result.per_cell_results) == 1


@needs_cv2
def test_whole_neighbours_specks_and_a_cell_broken_by_one_network_are_no_split() -> None:
    # The array alone: whole cells of both classes side by side.
    ones, zeros = _split_frame({})
    assert analyze_class_conflict_masks(ones, zeros).per_cell_results == ()
    # A zeros speck at the edge of a whole ones cell.
    x, y, _w, _h = _array_cells()[11]
    zeros_speck = zeros.copy()
    zeros_speck[y + 10 : y + 13, x + 12 : x + 14] = True
    assert _splits(analyze_class_conflict_masks(ones, zeros_speck)) == []
    # One network draws a cell in two pieces: its own broken cell, not a conflict of the pair.
    x, y, _w, _h = _array_cells()[12]
    ones_broken = ones.copy()
    ones_broken[y : y + 30, x : x + 12] = False
    ones_broken[y : y + 30, x : x + 5] = True
    ones_broken[y : y + 30, x + 7 : x + 12] = True
    zeros_without = zeros.copy()
    zeros_without[y : y + 30, x : x + 12] = False
    assert analyze_class_conflict_masks(ones_broken, zeros_without).per_cell_results == ()
    # Crumbs of both networks side by side (conductor grain): together far smaller than a cell.
    ones_crumbs, zeros_crumbs = ones.copy(), zeros.copy()
    ones_crumbs[120:126, 185:189] = True
    zeros_crumbs[120:126, 190:194] = True
    assert _splits(analyze_class_conflict_masks(ones_crumbs, zeros_crumbs)) == []

