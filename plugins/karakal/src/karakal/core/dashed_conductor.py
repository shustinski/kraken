"""Dashed conductors: a conductor line the network drew as a row of short dashes.

A dash is too small for a cell and has no grain around it, so the density zone of
conductor_ignore does not take it, and every dash is reported as debris. A dashed line is told
apart by its pieces: at least five of them on one horizontal or vertical line at a regular step,
small (median under half a cell) and mostly debris. Small debris on the line between its dashes
goes with it.

A row of broken cells looks much the same, and it is a real defect. It is kept. The cells around a
line are the normal ones and the broken pieces of at least a part of a cell (a row of broken cells
next to another). A line at the step of their rows, with its pieces in their columns (or rows) or
inside their boxes, with a fair share of cell-sized pieces, or with such broken pieces on the line
itself, is never taken for a conductor. Nor is a line of a grid of parallel rows (all runs of the
frame count for the grid, kept ones too), nor a short line on a frame with almost no normal cells.

Runs only with the conductor zone on, after the bank is fixed (decision Н3): it needs the bank's
cell size and the verdicts of the pieces. A dash is no example of the bank anyway (not cell-like).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Sequence

import numpy as np

DASHED_REASON = "dashed_conductor"

# A line of at least this many pieces ...
DASHED_MIN_PIECES = 5
# ... within this share of the cell's short side across the line ...
DASHED_LINE_TOLERANCE = 0.40
# ... with steps between this share of the short side and this many long sides of the cell ...
DASHED_MIN_STEP = 0.20
DASHED_MAX_STEP = 3.0
# ... each step within these shares of the line's running median (a crumb closer than that is
# skipped, a gap farther ends the line) ...
DASHED_STEP_LOW = 0.60
DASHED_STEP_HIGH = 1.45
# ... and a regular step overall (spread over mean of the steps).
DASHED_MAX_STEP_CV = 0.25
# Dashes are small and mostly debris; broken-geometry pieces of at least a quarter of a cell are
# never dashes (broken or merged cells, not parts of a thin conductor).
DASHED_MAX_MEDIAN_AREA = 0.45
DASHED_MIN_DEBRIS_SHARE = 0.70
DASHED_MAX_BAD_PIECE_AREA = 0.25
# Rows of cells are kept: a line with this share of cell-sized pieces (this share of the cell area) ...
DASHED_CELL_SIZED_AREA = 0.60
DASHED_MAX_CELL_SIZED_SHARE = 0.25
# ... or with more than this share of its pieces in a column (row) of the cells around it (normal
# cells and broken pieces of at least this share of the cell area): cells within this many long cell
# sides across the line, a piece within this share of the cell's short side of a cell along it; at
# least this many such cells make a lattice.
DASHED_LATTICE_PIECE_AREA = 0.25
DASHED_LATTICE_REACH = 3.0
DASHED_LATTICE_TOLERANCE = 0.35
DASHED_LATTICE_MIN_CELLS = 3
DASHED_MAX_LATTICE_SHARE = 0.50
# ... or keeping the step of the rows (columns) of those cells, within this share of it ...
DASHED_PITCH_TOLERANCE = 0.10
# ... or a part of a row of broken cells: at least this many pieces of a part of a cell's size on its
# line, among its pieces or within this many steps past its ends ...
DASHED_ROW_END_PIECES = 2
DASHED_ROW_END_STEPS = 3.0
# ... or running into a normal cell of the frame anywhere along its line (within this share of the
# short side of the cell's box across the line) ...
DASHED_OK_CONTINUATION_TOL = 0.25
# ... or part of a grid of parallel cell rows on the frame: at least this many overlapping parallel
# levels of the same direction, or a pair farther apart than this many long cell sides that share the
# same step (within DASHED_GRID_PAIR_STEP_TOL) and line up in the same columns (rows).
DASHED_GRID_MIN_LEVELS = 3
DASHED_GRID_OVERLAP = 0.25
DASHED_GRID_PAIR_GAP = 2.0
DASHED_GRID_PAIR_STEP_TOL = 0.15
DASHED_GRID_PAIR_ALIGN_SHARE = 0.60
# On a frame with fewer than DASHED_LATTICE_MIN_CELLS normal cells nothing tells a lone row of broken
# cells from a conductor: a line there is a conductor only with at least this many dashes or this many
# long cell sides of length.
DASHED_LONE_MIN_PIECES = 8
DASHED_LONE_MIN_LENGTH = 6.0


@dataclass(frozen=True, slots=True)
class DashPiece:
    """A piece that may be a dash: an error piece (debris or broken geometry) of the frame."""

    label: int
    cx: float
    cy: float
    area: int
    debris: bool


@dataclass(frozen=True, slots=True)
class DashedLine:
    labels: tuple[int, ...]
    horizontal: bool
    step: float


def _lines_along(
    pieces: Sequence[DashPiece], horizontal: bool, short: float, long: float
) -> list[tuple[list[int], list[float]]]:
    """Runs of pieces at a regular step along x (``horizontal``) or y: (indices, steps)."""

    along = np.asarray([p.cx if horizontal else p.cy for p in pieces], dtype=np.float64)
    across = np.asarray([p.cy if horizontal else p.cx for p in pieces], dtype=np.float64)
    order = np.argsort(across, kind="stable")
    sorted_across = across[order].tolist()
    band_tol = max(4.0, DASHED_LINE_TOLERANCE * short)
    min_step = max(4.0, DASHED_MIN_STEP * short)
    max_step = DASHED_MAX_STEP * long
    runs: list[tuple[list[int], list[float]]] = []
    taken: set[int] = set()
    last_end = 0
    for start in range(len(order)):
        end = bisect_right(sorted_across, sorted_across[start] + band_tol)
        # Only the widest bands: a band ending where the previous one ended is a part of it.
        if end <= last_end or end - start < DASHED_MIN_PIECES:
            continue
        last_end = end
        band = sorted((int(i) for i in order[start:end] if int(i) not in taken), key=lambda i: along[i])
        coords = [float(along[i]) for i in band]
        k = 0
        while k + DASHED_MIN_PIECES <= len(band):
            step0 = coords[k + 1] - coords[k]
            if not min_step <= step0 <= max_step:
                k += 1
                continue
            seq, steps, last = [k, k + 1], [step0], k + 1
            cur = k + 2
            while cur < len(band):
                step = coords[cur] - coords[last]
                median = float(np.median(steps))
                if step < DASHED_STEP_LOW * median:
                    cur += 1
                elif step <= DASHED_STEP_HIGH * median and step <= max_step:
                    seq.append(cur)
                    steps.append(step)
                    last = cur
                    cur += 1
                else:
                    break
            if len(seq) >= DASHED_MIN_PIECES:
                members = [band[i] for i in seq]
                runs.append((members, steps))
                taken.update(members)
                k = last + 1
            else:
                k += 1
    return runs


def _row_pitch(cells: np.ndarray, along_axis: int, across_axis: int, across_tol: float) -> float:
    """The step between neighbouring cells of one row (column), the median over the rows; 0 if the
    cells make no row. ``across_tol`` accounts for variable cell height/width within one row."""

    gaps = []
    for i in range(len(cells)):
        ahead = cells[
            (np.abs(cells[:, across_axis] - cells[i, across_axis]) <= across_tol)
            & (cells[:, along_axis] > cells[i, along_axis])
        ]
        if len(ahead):
            gaps.append(float((ahead[:, along_axis] - cells[i, along_axis]).min()))
    if len(gaps) < DASHED_LATTICE_MIN_CELLS - 1:
        return 0.0
    return float(np.median(gaps))


def _on_lattice(
    members: Sequence[DashPiece],
    step: float,
    horizontal: bool,
    cells: np.ndarray,
    cell_labels: np.ndarray,
    cell_boxes: np.ndarray,
    short: float,
    long: float,
    across_side: float,
) -> bool:
    """The line keeps the step of the rows (columns) of the cells nearby, or most of its pieces stand
    in their columns (rows for a vertical line) or inside their boxes (the broken-off foot of a
    broken cell)."""

    if cells.size == 0:
        return False
    along_axis, across_axis = (0, 1) if horizontal else (1, 0)
    along = np.asarray([(p.cx, p.cy)[along_axis] for p in members])
    across = float(np.median([(p.cx, p.cy)[across_axis] for p in members]))
    near = (
        (np.abs(cells[:, across_axis] - across) <= DASHED_LATTICE_REACH * long)
        & (cells[:, along_axis] >= along.min() - long)
        & (cells[:, along_axis] <= along.max() + long)
        # A cell-sized piece of the line itself is no neighbour of it.
        & ~np.isin(cell_labels, [p.label for p in members])
    )
    if np.count_nonzero(near) < DASHED_LATTICE_MIN_CELLS:
        return False
    across_tol = max(4.0, DASHED_LINE_TOLERANCE * short, 0.5 * across_side)
    pitch = _row_pitch(cells[near], along_axis, across_axis, across_tol)
    if pitch > 0 and abs(step - pitch) <= DASHED_PITCH_TOLERANCE * pitch:
        return True
    tolerance = DASHED_LATTICE_TOLERANCE * short
    offsets = np.abs(cells[near][None, :, along_axis] - along[:, None]).min(axis=1)
    aligned = offsets <= tolerance
    boxes = cell_boxes[near]
    if boxes.size:
        xy = np.asarray([(p.cx, p.cy) for p in members])
        inside = (
            (xy[:, None, 0] >= boxes[None, :, 0] - tolerance)
            & (xy[:, None, 0] <= boxes[None, :, 2] + tolerance)
            & (xy[:, None, 1] >= boxes[None, :, 1] - tolerance)
            & (xy[:, None, 1] <= boxes[None, :, 3] + tolerance)
        )
        aligned |= inside.any(axis=1)
    return float(np.count_nonzero(aligned)) > DASHED_MAX_LATTICE_SHARE * len(members)


def _on_normal_lattice(
    members: Sequence[DashPiece],
    step: float,
    horizontal: bool,
    normal_cells: np.ndarray,
    normal_boxes: np.ndarray,
    normal_pitch: float,
    short: float,
) -> bool:
    """The line keeps the frame's normal-cell step, stands in their columns (rows), or runs into a
    normal cell anywhere along its continuation."""

    along_axis, across_axis = (0, 1) if horizontal else (1, 0)
    if len(normal_cells) >= DASHED_LATTICE_MIN_CELLS:
        if normal_pitch > 0 and abs(step - normal_pitch) <= DASHED_PITCH_TOLERANCE * normal_pitch:
            return True
        along = np.asarray([(p.cx, p.cy)[along_axis] for p in members])
        col_tol = DASHED_LATTICE_TOLERANCE * short
        offsets = np.abs(normal_cells[None, :, along_axis] - along[:, None]).min(axis=1)
        if float(np.count_nonzero(offsets <= col_tol)) > DASHED_MAX_LATTICE_SHARE * len(members):
            return True
    if normal_boxes.size:
        across = float(np.median([(p.cx, p.cy)[across_axis] for p in members]))
        lo_col, hi_col = (1, 3) if horizontal else (0, 2)
        pad = DASHED_OK_CONTINUATION_TOL * short
        in_band = (across >= normal_boxes[:, lo_col] - pad) & (across <= normal_boxes[:, hi_col] + pad)
        if np.any(in_band):
            return True
    return False


def _on_broken_row(
    members: Sequence[DashPiece],
    pieces: Sequence[DashPiece],
    used: set[int],
    horizontal: bool,
    step: float,
    short: float,
    cell_area: float,
) -> bool:
    """Broken cells (pieces of a part of a cell's size, not of another dashed line) stand on the line
    among its pieces or run on past one of its ends: the line is a part of a row of broken cells.
    ``used`` may also hold pieces of a short lone chain that п.4 already rejected: those stay errors,
    but they do not count as a broken row for a neighbouring conductor."""

    along_axis, across_axis = (0, 1) if horizontal else (1, 0)
    along = [(p.cx, p.cy)[along_axis] for p in members]
    across = float(np.median([(p.cx, p.cy)[across_axis] for p in members]))
    reach = DASHED_ROW_END_STEPS * step
    band_tol = max(4.0, DASHED_LINE_TOLERANCE * short)
    labels = {p.label for p in members} | used
    broken = sum(
        1
        for p in pieces
        if p.label not in labels
        and p.area >= DASHED_LATTICE_PIECE_AREA * cell_area
        and abs((p.cx, p.cy)[across_axis] - across) <= band_tol
        and min(along) - reach <= (p.cx, p.cy)[along_axis] <= max(along) + reach
    )
    return broken >= DASHED_ROW_END_PIECES


def _grid_line_indices(
    prelim: Sequence[tuple[list[DashPiece], bool, float, list[float]]],
    short: float,
    long: float,
) -> set[int]:
    """Indices of candidate lines that form a parallel grid of cell rows on the frame: either a
    connected set of >= 3 overlapping parallel levels of the same direction, or a pair separated by
    at least 2 long cell sides with the same step and aligned columns (rows)."""

    if len(prelim) < 2:
        return set()
    band_tol = max(4.0, DASHED_LINE_TOLERANCE * short)
    col_tol = DASHED_LATTICE_TOLERANCE * short
    drop: set[int] = set()
    for horizontal in (True, False):
        along_axis, across_axis = (0, 1) if horizontal else (1, 0)
        idxs = [i for i, item in enumerate(prelim) if item[1] == horizontal]
        if len(idxs) < 2:
            continue
        # Merge broken segments lying on the same transverse level before checking parallel grids.
        items = []
        for i in idxs:
            members = prelim[i][0]
            along = np.asarray([(p.cx, p.cy)[along_axis] for p in members], dtype=np.float64)
            across = float(np.median([(p.cx, p.cy)[across_axis] for p in members]))
            items.append((across, float(along.min()), float(along.max()), i))
        items.sort(key=lambda t: t[0])
        levels: list[dict[str, object]] = []
        for across, lo, hi, i in items:
            if levels and across - float(levels[-1]["ac_max"]) <= 2.0 * band_tol:
                lv = levels[-1]
                lv["ac_max"] = across
                lv["ac_vals"].append(across)  # type: ignore[union-attr]
                lv["lo"] = min(float(lv["lo"]), lo)
                lv["hi"] = max(float(lv["hi"]), hi)
                lv["idxs"].append(i)  # type: ignore[union-attr]
            else:
                levels.append({"ac_max": across, "ac_vals": [across], "lo": lo, "hi": hi, "idxs": [i]})
        for lv in levels:
            lv["ac"] = float(np.median(lv["ac_vals"]))  # type: ignore[arg-type]

        count = len(levels)
        if count < 2:
            continue
        adj: list[set[int]] = [set() for _ in range(count)]
        for a in range(count):
            for b in range(a + 1, count):
                lo_a, hi_a = float(levels[a]["lo"]), float(levels[a]["hi"])
                lo_b, hi_b = float(levels[b]["lo"]), float(levels[b]["hi"])
                overlap = min(hi_a, hi_b) - max(lo_a, lo_b)
                min_len = min(hi_a - lo_a, hi_b - lo_b)
                if overlap < DASHED_GRID_OVERLAP * max(1.0, min_len):
                    continue
                adj[a].add(b)
                adj[b].add(a)
                if abs(float(levels[a]["ac"]) - float(levels[b]["ac"])) < DASHED_GRID_PAIR_GAP * long:
                    continue
                idxs_a: list[int] = levels[a]["idxs"]  # type: ignore[assignment]
                idxs_b: list[int] = levels[b]["idxs"]  # type: ignore[assignment]
                step_a = float(np.median([prelim[i][2] for i in idxs_a]))
                step_b = float(np.median([prelim[i][2] for i in idxs_b]))
                if abs(step_a - step_b) / max(step_a, step_b, 1e-6) > DASHED_GRID_PAIR_STEP_TOL:
                    continue
                pos_a = np.asarray([(p.cx, p.cy)[along_axis] for i in idxs_a for p in prelim[i][0]], dtype=np.float64)
                pos_b = np.asarray([(p.cx, p.cy)[along_axis] for i in idxs_b for p in prelim[i][0]], dtype=np.float64)
                ov_lo, ov_hi = max(lo_a, lo_b) - col_tol, min(hi_a, hi_b) + col_tol
                pa = pos_a[(pos_a >= ov_lo) & (pos_a <= ov_hi)]
                pb = pos_b[(pos_b >= ov_lo) & (pos_b <= ov_hi)]
                if len(pa) >= DASHED_LATTICE_MIN_CELLS and len(pb) >= DASHED_LATTICE_MIN_CELLS:
                    align = max(
                        float(np.count_nonzero(np.abs(pa[:, None] - pb[None, :]).min(axis=1) <= col_tol)) / len(pa),
                        float(np.count_nonzero(np.abs(pb[:, None] - pa[None, :]).min(axis=1) <= col_tol)) / len(pb),
                    )
                    if align >= DASHED_GRID_PAIR_ALIGN_SHARE:
                        drop.update(idxs_a)
                        drop.update(idxs_b)

        if count >= DASHED_GRID_MIN_LEVELS:
            seen: set[int] = set()
            for start in range(count):
                if start in seen:
                    continue
                comp: list[int] = []
                stack = [start]
                seen.add(start)
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for v in adj[u]:
                        if v not in seen:
                            seen.add(v)
                            stack.append(v)
                if len(comp) >= DASHED_GRID_MIN_LEVELS:
                    for u in comp:
                        drop.update(levels[u]["idxs"])  # type: ignore[arg-type]
    return drop


def find_dashed_lines(
    pieces: Sequence[DashPiece],
    cells: np.ndarray,
    *,
    cell_width: float,
    cell_height: float,
    cell_area: float,
    cell_labels: Sequence[int] | None = None,
    cell_boxes: np.ndarray | None = None,
    normal_cells: np.ndarray | None = None,
    normal_boxes: np.ndarray | None = None,
) -> list[DashedLine]:
    """Dashed conductor lines among ``pieces``; ``cells`` are the centres (x, y) of the frame's cells
    (normal ones and broken pieces of a part of a cell, labels in ``cell_labels``, boxes
    (x0, y0, x1, y1) in ``cell_boxes``), the lattice a row of broken cells stands in. ``normal_cells``
    and ``normal_boxes`` (when given) hold only the frame's normal cells for frame-wide pitch and
    continuation checks."""

    if len(pieces) < DASHED_MIN_PIECES or cell_area <= 0:
        return []
    # Broken-geometry pieces of at least a quarter of a cell are never dashes (kept in ``pieces`` for
    # the broken-row check so they still protect the rest of their row).
    candidates = [p for p in pieces if p.debris or p.area < DASHED_MAX_BAD_PIECE_AREA * cell_area]
    if len(candidates) < DASHED_MIN_PIECES:
        return []
    short = float(max(1.0, min(cell_width, cell_height)))
    long = float(max(1.0, cell_width, cell_height))
    band_tol = max(4.0, DASHED_LINE_TOLERANCE * short)
    cells = np.asarray(cells, dtype=np.float64).reshape(-1, 2)
    labels = np.asarray(cell_labels if cell_labels is not None else [-1] * len(cells), dtype=np.int64)
    boxes = np.asarray(cell_boxes if cell_boxes is not None else np.empty((0, 4)), dtype=np.float64).reshape(-1, 4)
    if len(boxes) != len(cells):
        boxes = np.empty((len(cells), 0))
    ok_cells = np.asarray(normal_cells if normal_cells is not None else np.empty((0, 2)), dtype=np.float64).reshape(-1, 2)
    ok_boxes = np.asarray(normal_boxes if normal_boxes is not None else np.empty((0, 4)), dtype=np.float64).reshape(-1, 4)
    if len(ok_boxes) != len(ok_cells):
        ok_boxes = np.empty((0, 4), dtype=np.float64)
    few_normal = len(ok_cells) < DASHED_LATTICE_MIN_CELLS
    ok_pitch: dict[bool, float] = {}

    def normal_pitch(horizontal: bool) -> float:
        if horizontal not in ok_pitch:
            if few_normal:
                ok_pitch[horizontal] = 0.0
            elif horizontal:
                ok_pitch[horizontal] = _row_pitch(ok_cells, 0, 1, max(band_tol, 0.5 * cell_height))
            else:
                ok_pitch[horizontal] = _row_pitch(ok_cells, 1, 0, max(band_tol, 0.5 * cell_width))
        return ok_pitch[horizontal]

    # Every run that looks like a dashed line, kept or not: the grid of cell rows is told by all of them,
    # so a row a protection already kept still makes the rest of its grid. A short lone chain that п.4
    # already rejected (few normal cells, too few dashes and too short) stays an error, but its pieces
    # must not count as a broken row for a neighbouring real dashed line.
    raw: list[tuple[list[DashPiece], bool, float, list[float], bool, bool, bool]] = []
    for horizontal in (True, False):
        along_axis = 0 if horizontal else 1
        across_side = float(cell_height if horizontal else cell_width)
        for members_idx, steps in _lines_along(candidates, horizontal, short, long):
            members = [candidates[i] for i in members_idx]
            step_cv = float(np.std(steps) / max(1e-6, float(np.mean(steps))))
            areas = np.asarray([p.area for p in members], dtype=np.float64)
            debris_share = sum(1 for p in members if p.debris) / len(members)
            if step_cv > DASHED_MAX_STEP_CV:
                continue
            if float(np.median(areas)) > DASHED_MAX_MEDIAN_AREA * cell_area or debris_share < DASHED_MIN_DEBRIS_SHARE:
                continue
            if np.count_nonzero(areas >= DASHED_CELL_SIZED_AREA * cell_area) >= DASHED_MAX_CELL_SIZED_SHARE * len(members):
                continue
            med_step = float(np.median(steps))
            along = [(p.cx, p.cy)[along_axis] for p in members]
            on_lattice = _on_lattice(members, med_step, horizontal, cells, labels, boxes, short, long, across_side)
            on_normal = _on_normal_lattice(
                members, med_step, horizontal, ok_cells, ok_boxes, normal_pitch(horizontal), short
            )
            on_lone = (
                few_normal
                and len(members) < DASHED_LONE_MIN_PIECES
                and max(along) - min(along) < DASHED_LONE_MIN_LENGTH * long
            )
            raw.append((members, horizontal, med_step, steps, on_lattice, on_normal, on_lone))

    # Pieces of chains kept only by п.4: still errors, but not "broken cells" for another line.
    # A short chain that is itself a broken row (_on_broken_row with an empty used set) still shields
    # its neighbours: its pieces stay available as broken cells even though п.4 rejected it.
    lone_only_labels = {
        p.label
        for members, horizontal, med_step, _st, on_lattice, on_normal, on_lone in raw
        if on_lone
        and not on_lattice
        and not on_normal
        and not _on_broken_row(members, pieces, set(), horizontal, med_step, short, cell_area)
        for p in members
    }

    chains: list[tuple[list[DashPiece], bool, float, list[float]]] = []
    kept: list[bool] = []
    used: set[int] = set()
    for members, horizontal, med_step, steps, on_lattice, on_normal, on_lone in raw:
        if any(p.label in used for p in members):
            continue
        on_broken = _on_broken_row(
            members, pieces, used | lone_only_labels, horizontal, med_step, short, cell_area
        )
        protected = on_lattice or on_broken or on_normal or on_lone
        chains.append((members, horizontal, med_step, steps))
        kept.append(protected)
        if not protected:
            used.update(p.label for p in members)

    drop = _grid_line_indices(chains, short, long)
    found: list[DashedLine] = []
    final_used: set[int] = set()
    for index, (members, horizontal, med_step, steps) in enumerate(chains):
        if kept[index] or index in drop:
            continue
        full = members + _between_dashes(members, candidates, used | final_used, horizontal, med_step, short, cell_area)
        final_used.update(p.label for p in full)
        found.append(DashedLine(tuple(p.label for p in full), horizontal, float(np.mean(steps))))
    return found


def _between_dashes(
    members: Sequence[DashPiece],
    pieces: Sequence[DashPiece],
    used: set[int],
    horizontal: bool,
    step: float,
    short: float,
    cell_area: float,
) -> list[DashPiece]:
    """Small debris on the line between its dashes, or closer past its end than the regular step
    lets (a dash broken in two, a crumb the step skipped): a part of the same conductor."""

    along_axis, across_axis = (0, 1) if horizontal else (1, 0)
    along = [(p.cx, p.cy)[along_axis] for p in members]
    across = float(np.median([(p.cx, p.cy)[across_axis] for p in members]))
    band_tol = max(4.0, DASHED_LINE_TOLERANCE * short)
    skip = DASHED_STEP_LOW * step
    labels = {p.label for p in members} | used
    return [
        p
        for p in pieces
        if p.debris
        and p.label not in labels
        and p.area <= DASHED_MAX_MEDIAN_AREA * cell_area
        and abs((p.cx, p.cy)[across_axis] - across) <= band_tol
        and min(along) - skip < (p.cx, p.cy)[along_axis] < max(along) + skip
    ]
