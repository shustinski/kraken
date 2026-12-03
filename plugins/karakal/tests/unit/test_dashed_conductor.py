"""Stage 4 rules of the cell check: dashed conductors (and rows of broken cells kept), the edge of the
conductor zone, holes and deep notches."""

from __future__ import annotations

import numpy as np
import pytest

from karakal.core import conductor_ignore
from karakal.core import error_classes as ec
from karakal.core.bank_edit import CODE_HOLE, CODE_NOTCH, NORM_WARN, classify_for_norm
from karakal.core.cell_components import extract_components
from karakal.core.cell_error_adapter import to_grid_frame_result
from karakal.core.cell_error_analysis import CellErrorConfig, analyze_cell_errors, layer_piece_classes, notch_depth
from karakal.core.dashed_conductor import DASHED_REASON, DashPiece, find_dashed_lines
from karakal.core.normal_bank import build_normal_bank
from karakal.core.synthetic_masks import SyntheticLayout, normal_frame

CELL_W, CELL_H, CELL_AREA = 18.0, 40.0, 720.0
FULL = SyntheticLayout(fill=1.0)


@pytest.fixture(scope="module")
def bank():
    return build_normal_bank([extract_components(normal_frame(seed=seed).mask) for seed in range(100, 105)])


def _dashes(count: int, *, step: float = 46.0, x0: float = 62.0, y: float = 85.0, area: int = 30, debris: int | None = None):
    debris = count if debris is None else debris
    return [DashPiece(index + 1, x0 + index * step, y, area, index < debris) for index in range(count)]


def _lattice_cells() -> np.ndarray:
    # Centres of a full lattice of the synthetic layout: columns at 39 + 46k, rows at 50 + 70k.
    return np.asarray([(39.0 + 46.0 * col, 50.0 + 70.0 * row) for row in range(6) for col in range(13)])


# Three normal cells far from every line, each in a row and a column of its own (no pitch of rows):
# a frame with normal cells, none of them near the lines (with fewer than three a short line is
# never taken).
FAR_NORMAL = np.asarray([(5000.0, 3000.0), (5300.0, 3400.0), (5600.0, 3800.0)])
FAR_NORMAL_BOXES = np.asarray([(x - 9.0, y - 20.0, x + 9.0, y + 20.0) for x, y in FAR_NORMAL])


def _find(pieces, cells=None, *, normal=True, **kwargs):
    cells = np.zeros((0, 2)) if cells is None else cells
    if normal:
        kwargs.setdefault("normal_cells", FAR_NORMAL)
        kwargs.setdefault("normal_boxes", FAR_NORMAL_BOXES)
    return find_dashed_lines(pieces, cells, cell_width=CELL_W, cell_height=CELL_H, cell_area=CELL_AREA, **kwargs)


# --- the detector on its own -------------------------------------------------------------------


def test_a_row_of_small_debris_at_an_even_step_is_a_dashed_line() -> None:
    (line,) = _find(_dashes(6))
    assert line.horizontal and line.labels == (1, 2, 3, 4, 5, 6)
    assert line.step == pytest.approx(46.0)


def test_a_vertical_dashed_line_is_found_too() -> None:
    pieces = [DashPiece(index + 1, 25.0, 40.0 + 60.0 * index, 30, True) for index in range(5)]
    (line,) = _find(pieces)
    assert not line.horizontal


def test_four_dashes_are_not_a_line() -> None:
    assert _find(_dashes(4)) == []


def test_an_uneven_step_is_no_dashed_line() -> None:
    xs = [60.0, 100.0, 160.0, 190.0, 250.0, 280.0]
    assert _find([DashPiece(index + 1, x, 85.0, 30, True) for index, x in enumerate(xs)]) == []


def test_a_line_of_big_pieces_or_mostly_broken_cells_is_no_dashed_line() -> None:
    assert _find(_dashes(6, area=int(0.5 * CELL_AREA))) == []
    # Debris share under 0.7: three of six pieces are broken geometry.
    assert _find(_dashes(6, debris=3)) == []


def test_a_line_with_cell_sized_pieces_is_kept_as_a_row_of_cells() -> None:
    pieces = _dashes(8)
    pieces[1] = DashPiece(2, pieces[1].cx, pieces[1].cy, int(0.7 * CELL_AREA), True)
    pieces[4] = DashPiece(5, pieces[4].cx, pieces[4].cy, int(0.7 * CELL_AREA), True)
    assert _find(pieces) == []
    pieces[4] = DashPiece(5, pieces[4].cx, pieces[4].cy, 30, True)
    assert len(_find(pieces)) == 1


def test_pieces_in_the_columns_of_normal_cells_are_a_row_of_broken_cells() -> None:
    # Every other column of the lattice (step 92): a row of broken cells; at its own step a conductor.
    in_columns = _dashes(6, step=92.0, x0=39.0 + 46.0, y=190.0)
    assert len(_find(in_columns)) == 1
    assert _find(in_columns, _lattice_cells()) == []
    between = _dashes(6, step=30.0, x0=60.0, y=190.0)
    assert len(_find(between, _lattice_cells())) == 1


def test_a_line_at_the_step_of_the_rows_nearby_is_a_row_of_broken_cells() -> None:
    # The step of the lattice (46 px), off its columns: still the remains of a row of cells.
    shifted = _dashes(6, step=46.0, x0=39.0 + 23.0, y=190.0)
    assert len(_find(shifted)) == 1
    assert _find(shifted, _lattice_cells()) == []


def test_pieces_inside_the_boxes_of_broken_cells_are_their_broken_off_feet() -> None:
    # Broken cells of two staggered rows (each at a step of 184 px), each with a foot broken off.
    xs = [100.0 + 92.0 * k for k in range(6)]
    ys = [160.0 if k % 2 == 0 else 220.0 for k in range(6)]
    cells = np.asarray(list(zip(xs, ys)))
    boxes = np.asarray([(x - 9.0, y - 20.0, x + 20.0, y + 30.0) for x, y in zip(xs, ys)])
    feet = [DashPiece(index + 1, x + 16.0, 195.0, 30, True) for index, x in enumerate(xs)]
    found = _find(feet, cells)
    assert len(found) == 1  # by the columns alone the feet stand off the cells
    assert _find(feet, cells, cell_boxes=boxes) == []


def test_a_line_running_into_broken_cells_is_their_row() -> None:
    pieces = _dashes(6, step=30.0, x0=60.0)
    # Two broken pieces of a part of a cell's size go on along the line, two and three steps past its end.
    tail = [DashPiece(20 + k, 210.0 + 30.0 * (2 + k), 85.0, int(0.3 * CELL_AREA), False) for k in range(2)]
    assert len(_find(pieces + tail[:1])) == 1
    assert _find(pieces + tail) == []


def test_small_debris_between_the_dashes_goes_with_the_line() -> None:
    pieces = _dashes(6, step=30.0, x0=60.0)
    crumb = DashPiece(30, 60.0 + 30.0 * 2 + 9.0, 86.0, 8, True)  # closer than the step lets
    beyond = DashPiece(31, 60.0 + 30.0 * 5 + 50.0, 85.0, 30, True)  # past the end, off the step
    (line,) = _find(pieces + [crumb, beyond])
    assert 30 in line.labels and 31 not in line.labels


def test_parallel_grid_of_rows_is_kept_as_errors_while_single_perpendicular_conductor_stays() -> None:
    # Three overlapping horizontal rows at cell-like steps (a grid of cell rows), plus one vertical conductor.
    rows = [
        DashPiece(row * 10 + k + 1, 100.0 + 36.0 * k, 120.0 + 180.0 * row, 30, True)
        for row in range(3)
        for k in range(6)
    ]
    vertical = [DashPiece(100 + k, 420.0, 80.0 + 50.0 * k, 30, True) for k in range(6)]
    found = _find(rows + vertical)
    assert len(found) == 1
    assert not found[0].horizontal
    assert set(found[0].labels) == {100 + k for k in range(6)}


def test_aligned_far_pair_of_rows_is_kept_while_two_edges_of_a_bus_are_found() -> None:
    # Two far parallel rows (gap 220 px >= 2*CELL_H) with the same step in the same columns -> cell rows.
    aligned_pair = [
        DashPiece(row * 10 + k + 1, 100.0 + 36.0 * k, 100.0 + 220.0 * row, 30, True)
        for row in range(2)
        for k in range(6)
    ]
    assert _find(aligned_pair) == []
    # Two close edges of one bus (gap 55 px < 2*CELL_H) with different steps -> both edges are conductors.
    edge1 = [DashPiece(1 + k, 100.0 + 48.0 * k, 500.0, 25, True) for k in range(6)]
    edge2 = [DashPiece(20 + k, 112.0 + 34.0 * k, 555.0, 25, True) for k in range(7)]
    assert len(_find(edge1 + edge2)) == 2


def test_row_step_with_variable_cell_height_still_protects_a_line() -> None:
    # One row of normal cells with alternating heights (40 px and 72 px, top-aligned): their cy
    # alternates by 16 px (> 0.4 * CELL_W = 7.2 px), yet they form one row with step 46 px.
    normal_cells = np.asarray(
        [(40.0 + 46.0 * k, 120.0 if k % 2 == 0 else 136.0) for k in range(8)],
        dtype=np.float64,
    )
    normal_boxes = np.asarray(
        [(x - 9.0, 100.0, x + 9.0, 140.0 if k % 2 == 0 else 172.0) for k, (x, _y) in enumerate(normal_cells)],
        dtype=np.float64,
    )
    # Candidate line far below (y = 500), off the normal columns (x shifted by +23 px), at step 46 px.
    candidate = _dashes(6, step=46.0, x0=63.0, y=500.0)
    assert (
        find_dashed_lines(
            candidate,
            normal_cells,
            cell_width=CELL_W,
            cell_height=CELL_H,
            cell_area=CELL_AREA,
            normal_cells=normal_cells,
            normal_boxes=normal_boxes,
        )
        == []
    )


def test_normal_cell_on_the_continuation_of_a_line_keeps_it_as_errors() -> None:
    # Line at y = 200 with its own step (30 px), far from a single normal cell at x = 900.
    candidate = _dashes(6, step=30.0, x0=60.0, y=200.0)
    on_line_cell = np.asarray([[900.0, 205.0]], dtype=np.float64)
    on_line_box = np.asarray([[891.0, 185.0, 909.0, 225.0]], dtype=np.float64)
    assert (
        find_dashed_lines(
            candidate,
            on_line_cell,
            cell_width=CELL_W,
            cell_height=CELL_H,
            cell_area=CELL_AREA,
            normal_cells=on_line_cell,
            normal_boxes=on_line_box,
        )
        == []
    )
    # Same normal cell shifted away across y (box 260..300): line is clear and found as a conductor.
    away_cell = np.vstack([[[900.0, 280.0]], FAR_NORMAL])
    away_box = np.vstack([[[891.0, 260.0, 909.0, 300.0]], FAR_NORMAL_BOXES])
    assert (
        len(
            find_dashed_lines(
                candidate,
                away_cell,
                cell_width=CELL_W,
                cell_height=CELL_H,
                cell_area=CELL_AREA,
                normal_cells=away_cell,
                normal_boxes=away_box,
            )
        )
        == 1
    )


def test_large_bad_geometry_piece_is_never_a_dash() -> None:
    # 5 small debris + 1 large bad_geometry (>= 0.25 * CELL_AREA = 180 px) at the end of the same line:
    # the large bad_geometry piece is excluded from dashes, while the 5 small debris dashes remain.
    dashes = _dashes(5, step=30.0, x0=60.0, y=85.0, area=30)
    big_bad = DashPiece(99, 60.0 + 30.0 * 5, 85.0, int(0.35 * CELL_AREA), False)
    (line,) = _find(dashes + [big_bad])
    assert 99 not in line.labels
    assert set(line.labels) == {1, 2, 3, 4, 5}
    # If removing the large bad_geometry piece leaves fewer than 5 dashes, no line is taken at all.
    assert _find(_dashes(4, step=30.0, x0=60.0, y=85.0, area=30) + [big_bad]) == []


def test_rows_a_protection_kept_still_make_a_grid_with_the_rest() -> None:
    # Five overlapping rows of small pieces 40 px apart (staggered by 8 px so no column makes a line).
    rows = [
        DashPiece(row * 10 + k + 1, 100.0 + 36.0 * k + 8.0 * row, 100.0 + 40.0 * row, 30, True)
        for row in range(5)
        for k in range(6)
    ]
    # Rows 2..4 run into two broken pieces past their end: the broken-row protection keeps them.
    tails = [
        DashPiece(100 + row * 10 + k, 280.0 + 36.0 * (2 + k) + 8.0 * row, 100.0 + 40.0 * row, int(0.3 * CELL_AREA), False)
        for row in range(2, 5)
        for k in range(2)
    ]
    # Rows 0 and 1 are left; 40 px apart (< 2 long sides), they are no aligned far pair, yet with the
    # kept rows they are one grid of five rows.
    assert _find(rows + tails) == []
    assert len(_find(rows[:12])) == 2  # the same two rows alone: two lines


def test_a_short_line_on_a_frame_without_normal_cells_is_kept() -> None:
    # Six small pieces, 150 px long (< 6 long sides = 240 px), no normal cells on the frame.
    assert _find(_dashes(6, step=30.0, x0=60.0), normal=False) == []
    assert len(_find(_dashes(6, step=30.0, x0=60.0))) == 1


def test_lone_rejected_line_does_not_break_a_neighboring_conductor() -> None:
    # Frame without normal cells. Short vertical line (6 dashes, 150 px < 6 long) with two large
    # debris pieces: п.4 keeps it as errors. Long vertical conductor on the same column (10 dashes):
    # its large neighbours must not count as a broken row, so the long line stays a dashed conductor.
    short = [DashPiece(1 + k, 100.0, 50.0 + 30.0 * k, 30, True) for k in range(4)]
    short += [
        DashPiece(5, 100.0, 50.0 + 30.0 * 4, int(0.30 * CELL_AREA), True),
        DashPiece(6, 100.0, 50.0 + 30.0 * 5, int(0.30 * CELL_AREA), True),
    ]
    long_line = [DashPiece(20 + k, 100.0, 250.0 + 55.0 * k, 30, True) for k in range(10)]
    assert _find(short, normal=False) == []
    (only_long,) = _find(long_line, normal=False)
    assert set(only_long.labels) == {20 + k for k in range(10)}
    found = _find(short + long_line, normal=False)
    assert len(found) == 1
    assert set(found[0].labels) == {20 + k for k in range(10)}
    # The same places as large BAD_GEOMETRY (not dash candidates) still protect a neighbour as a broken row.
    stray = [
        DashPiece(105, 100.0, 50.0 + 30.0 * 4, int(0.30 * CELL_AREA), False),
        DashPiece(106, 100.0, 50.0 + 30.0 * 5, int(0.30 * CELL_AREA), False),
    ]
    assert _find(stray + long_line, normal=False) == []


def test_broken_row_rejected_by_lone_still_shields_a_neighbour() -> None:
    # Frame without normal cells. Short vertical row (6 pieces, < 8 and < 6 long) with large debris
    # among them; two more large debris stand before it on the same column (they make _on_broken_row
    # true for the short row, but sit too far to shield the neighbour alone). п.4 keeps the short row
    # as errors, yet because it is itself a broken row its large members still shield the longer
    # neighbour (8 dashes) on the same column.
    # Two large debris before the short row: close to each other so _lines_along does not join
    # them to the short row (gap 100-15 >> 1.45 * their step), yet inside the short row's broken-row reach.
    head = [
        DashPiece(7, 100.0, 10.0, int(0.30 * CELL_AREA), True),
        DashPiece(8, 100.0, 15.0, int(0.32 * CELL_AREA), True),
    ]
    short = [
        DashPiece(1, 100.0, 100.0, 30, True),
        DashPiece(2, 100.0, 130.0, 30, True),
        DashPiece(3, 100.0, 160.0, int(0.30 * CELL_AREA), True),
        DashPiece(4, 100.0, 190.0, 30, True),
        DashPiece(5, 100.0, 220.0, int(0.35 * CELL_AREA), True),
        DashPiece(6, 100.0, 250.0, 30, True),
    ]
    long_line = [DashPiece(20 + k, 100.0, 310.0 + 50.0 * k, 30, True) for k in range(8)]
    assert _find(head + short, normal=False) == []
    assert len(_find(long_line, normal=False)) == 1
    # Without the short row's large members the head alone is out of reach of the long line.
    assert len(_find(head + long_line, normal=False)) == 1
    assert _find(head + short + long_line, normal=False) == []


def test_a_long_line_on_a_frame_without_normal_cells_is_a_conductor() -> None:
    (line,) = _find(_dashes(10, step=30.0, x0=60.0), normal=False)
    assert len(line.labels) == 10
    # Six dashes, but 250 px long (>= 240 px).
    assert len(_find(_dashes(6, step=50.0, x0=60.0), normal=False)) == 1


def test_crossing_lines_never_share_a_piece() -> None:
    horizontal = [DashPiece(1 + k, 60.0 + 30.0 * k, 200.0, 30, True) for k in range(11)]
    # The vertical line at x=222 has a dash at y=202: on the horizontal line, between its dashes
    # (closer than its step, so no dash of it), where its small debris would be taken.
    vertical = [DashPiece(50 + k, 222.0, 52.0 + 30.0 * k, 30, True) for k in range(11)]
    found = _find(horizontal + vertical)
    assert len(found) == 2
    labels = [label for line in found for label in line.labels]
    assert len(labels) == len(set(labels))
    (column,) = [line for line in found if not line.horizontal]
    assert 55 in column.labels


# --- the detector in the analysis --------------------------------------------------------------


def _with_dashes(frame_mask: np.ndarray, xs, y: int, size=(10, 3)) -> np.ndarray:
    mask = frame_mask.copy()
    w, h = size
    for x in xs:
        mask[y : y + h, int(x) - w // 2 : int(x) - w // 2 + w] = 255
    return mask


def test_a_dashed_conductor_is_ignored_only_with_the_zone_on(bank) -> None:
    base = normal_frame(FULL, seed=1).mask
    # A step of its own: at the step of the rows (46 px) the line would be kept as a row of cells.
    xs = [60 + 30 * k for k in range(8)]
    mask = _with_dashes(base, xs, 84)
    on = analyze_cell_errors(mask, bank)
    dashes = [region for region in on.ignore_regions if DASHED_REASON in region.reasons]
    assert len(dashes) == 8
    assert not any(region.error_class == ec.DEBRIS for region in on.regions)
    assert on.diagnostics["dashed_conductor_pieces"] == 8
    off = analyze_cell_errors(mask, bank, config=CellErrorConfig(conductor_zone=False))
    assert not off.ignore_regions
    assert sum(1 for region in off.regions if region.error_class == ec.DEBRIS) == 8
    # The pair takes the layer's classes from the same verdicts.
    labels = {label for region in dashes for label in region.component_ids}
    classes = layer_piece_classes(mask, bank)
    assert {classes[label] for label in labels} == {ec.IGNORE}
    # For the matrix and the frame window a dash is a conductor zone record with its own detail.
    records = [cell for cell in to_grid_frame_result(on).per_cell_results if cell.status == "zone"]
    assert len(records) == 8
    assert all(cell.reasons == ("conductor_zone",) for cell in records)
    assert all(dict(cell.feature_snapshot).get(f"reason:{DASHED_REASON}") == 1.0 for cell in records)


def test_a_piece_found_twice_gets_the_dashed_reason_once(bank, monkeypatch) -> None:
    from karakal.core import cell_error_analysis

    original = cell_error_analysis.find_dashed_lines

    def twice(*args, **kwargs):
        lines = original(*args, **kwargs)
        return lines + lines[:1]

    monkeypatch.setattr(cell_error_analysis, "find_dashed_lines", twice)
    mask = _with_dashes(normal_frame(FULL, seed=1).mask, [60 + 30 * k for k in range(8)], 84)
    result = analyze_cell_errors(mask, bank)
    dashes = [region for region in result.ignore_regions if DASHED_REASON in region.reasons]
    assert len(dashes) == 8
    assert all(region.reasons.count(DASHED_REASON) == 1 for region in dashes)


def test_a_row_of_broken_cells_stays_debris_with_the_zone_on(bank) -> None:
    frame = normal_frame(FULL, seed=2)
    mask = frame.mask.copy()
    # Row at y=170: every cell keeps only its top 7 px (a fifth of the cell, debris).
    for x, y, w, h in frame.cells:
        if y == 170 and 0 <= x and x + w <= mask.shape[1]:
            mask[y + 7 : y + h, x : x + w] = 0
    result = analyze_cell_errors(mask, bank)
    broken = [region for region in result.regions if region.bbox[1] == 170]
    assert len(broken) >= 10
    assert all(region.error_class == ec.DEBRIS for region in broken)
    assert not any(DASHED_REASON in region.reasons for region in result.ignore_regions)


# --- the edge of the conductor zone ------------------------------------------------------------


def test_a_piece_a_quarter_inside_the_zone_goes_with_it_and_cells_stay_protected(monkeypatch) -> None:
    image = np.zeros((200, 200), dtype=np.uint8)
    image[70:76, 90:110] = 255  # debris, 30 % inside the zone (x < 96)
    image[120:126, 92:112] = 255  # debris, 20 % inside
    image[10:50, 80:98] = 255  # a cell, 89 % inside
    components = extract_components(image)
    zone = np.zeros(image.shape, dtype=bool)
    zone[:, :96] = True
    monkeypatch.setattr(conductor_ignore, "_density_zone", lambda *_args, **_kwargs: (zone.copy(), 60))
    final = conductor_ignore.final_ignore(
        components, cell_area=CELL_AREA, is_cell_like=lambda item: item.area >= 0.6 * CELL_AREA
    )
    by_box = {(item.bbox[0], item.bbox[1]): item.label for item in components.components}
    assert by_box[(90, 70)] in final.ignored_labels
    assert by_box[(92, 120)] in final.near_labels
    assert by_box[(80, 10)] in final.protected_labels
    assert not final.zone[10:50, 80:98].any()


# --- holes and notches -------------------------------------------------------------------------


def _one_cell(cut) -> np.ndarray:
    image = np.zeros((120, 120), dtype=np.uint8)
    image[40:80, 50:68] = 255
    cut(image)
    return image


def _cell_region(result):
    assert len(result.regions) <= 1
    return result.regions[0] if result.regions else None


def test_a_hole_of_one_and_a_half_percent_breaks_the_cell(bank) -> None:
    def small(image):
        image[55:59, 57:60] = 0  # 12 px

    def larger(image):
        image[55:59, 57:62] = 0  # 20 px: over 16 px and 1.5 % of the cell

    assert _cell_region(analyze_cell_errors(_one_cell(small), bank)) is None
    region = _cell_region(analyze_cell_errors(_one_cell(larger), bank))
    assert region is not None and region.error_class == ec.BAD_GEOMETRY and "hole" in region.reasons


def test_a_deep_notch_breaks_the_cell_and_a_shallow_one_does_not(bank) -> None:
    def deep(image):
        image[57:61, 50:59] = 0  # 9 px into the 18 px wide cell

    def shallow(image):
        image[57:61, 50:54] = 0  # 4 px

    region = _cell_region(analyze_cell_errors(_one_cell(deep), bank))
    assert region is not None and region.error_class == ec.BAD_GEOMETRY and "deep_notch" in region.reasons
    assert dict(region.feature_snapshot)["notch_depth"] >= 8.0
    shallow_region = _cell_region(analyze_cell_errors(_one_cell(shallow), bank))
    assert shallow_region is None or "deep_notch" not in shallow_region.reasons


def test_notch_depth_of_a_rectangle_is_zero_and_of_a_slot_its_depth() -> None:
    plain = extract_components(_one_cell(lambda image: None)).components[0]
    assert notch_depth(plain.contour) == 0.0
    slot = extract_components(_one_cell(lambda image: image.__setitem__((slice(57, 61), slice(50, 60)), 0))).components[0]
    assert notch_depth(slot.contour) == pytest.approx(10.0, abs=1.5)


def test_a_notch_asks_before_the_cell_goes_to_the_bank() -> None:
    assert classify_for_norm(["broken_geometry"], ["reason:deep_notch"]).code == CODE_NOTCH
    assert classify_for_norm(["broken_geometry"], ["reason:deep_notch"]).action == NORM_WARN
    assert classify_for_norm(["broken_geometry"], ["reason:hole", "reason:deep_notch"]).code == CODE_HOLE
    assert classify_for_norm(["broken_geometry"], ["reason:deep_notch", "reason:shape"]).action != NORM_WARN
