"""Frame lattice sites and seam matching for neighbour frames.

Used by sparse-cell marking in the cell check. The former memory-map assembly / export /
UI lived next to this code and has been removed; old project pickles that embed a MemoryMap
still load via the thin stubs in ``memory_map``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - OpenCV is a hard dependency of the app
    cv2 = None

from .mask_normalization import binarize_mask

OUTSIDE = 0
EMPTY = 1
ONE = 2
ZERO = 3
CONFLICT = 4
DEFECT = 5
PARTIAL = 6
STATE_NAMES = {
    OUTSIDE: "outside",
    EMPTY: "empty",
    ONE: "one",
    ZERO: "zero",
    CONFLICT: "conflict",
    DEFECT: "defect",
    PARTIAL: "partial",
}
PAINTED = (ONE, ZERO, CONFLICT, DEFECT)

MODE_PAIR = "pair"
MODE_ONES = "ones"
MODE_ZEROS = "zeros"

SEAM_BITS = "bits"
SEAM_AMBIGUOUS = "ambiguous"
SEAM_FAILED = "failed"
SEAM_EMPTY = "empty"
SEAM_INCONSISTENT = "inconsistent"

PLACED_BITS = "bits"
# No trusted seam: joined to the island of its neighbours by the usual offset (or, without sites,
# put where the usual offsets put it).
PLACED_ESTIMATED = "estimated"
# Sites but no trusted seam and no island around: an island of its own.
PLACED_ALONE = "alone"


@dataclass(frozen=True, slots=True)
class Pitch:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class MemoryMapConfig:
    # Clean cell: area within this share of the typical cell area.
    clean_area: tuple[float, float] = (0.6, 1.5)
    # A painted piece smaller than this share of a cell, on a site, is a fragment (DEFECT).
    fragment_area: float = 0.5
    # Cells of one phase group: phase within this share of the pitch on each axis.
    phase_tolerance: float = 0.2
    # A phase group needs at least this many clean cells (and this share of them).
    min_group_cells: int = 6
    min_group_share: float = 0.03
    # More phases than this in one frame is noise, not blocks.
    max_groups: int = 8
    # A cell is centred on a site when its centroid is within this share of the pitch.
    centre_tolerance: float = 0.25
    # Holes in a block up to this many sites are closed into it.
    close_sites: int = 5
    # A block of a frame needs this many clean cells on its sites, and this share of its box:
    # stray cell-sized specks in the periphery do not make memory.
    min_block_cells: int = 24
    min_edge_block_cells: int = 6
    min_block_density: float = 0.2
    # Overlapping phase groups: a place goes to the group with more cells within this many sites.
    owner_sites: int = 2
    # An edge line of a block with fewer cells than this share of the block's density is cut.
    edge_trim: float = 0.3
    edge_trim_sites: int = 16
    # A painted piece larger than this many cells is a conductor or periphery, not memory: its
    # sites are outside the memory (merged cells up to this size stay defects).
    conductor_cells: float = 6.0
    # An empty site this close to the frame edge (share of the pitch) may hold a cut cell.
    edge_margin: float = 0.4
    # Seams: sites to compare, agreement to trust, lead over the next translation. 24 random bits
    # agree by chance about once in a million; a memory strip of a few rows still gets compared.
    min_compared: int = 24
    min_agreement: float = 0.98
    min_lead: float = 0.05
    # Overlap window, in sites: up to this many columns (rows) and this much shift across.
    max_overlap_sites: int = 10
    max_shift_sites: int = 4
    # A trusted seam off the placement by more than this share of the pitch is inconsistent.
    seam_tolerance: float = 0.3
    # A line of at least this many sites with this little painted is a gap between blocks.
    gap_min_sites: int = 8
    gap_max_painted: float = 0.02
    # Blocks of the field smaller than this are dropped (strays of the periphery at frame edges).
    min_block_sites: int = 256
    # A block with almost nothing painted is not memory (a regular periphery structure).
    min_block_painted: float = 0.05
    # A block smaller than this share of the largest one is a service block.
    service_share: float = 0.02
    # Islands (frames sewn together by bits) lie at least this many sites apart on the field.
    island_gap_sites: int = 4
    # A frame with no trusted seam joins an island when this many of its neighbours are in it.
    attach_neighbours: int = 2


# --- Pitch --------------------------------------------------------------------------------------


def _components(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    return labels, stats, centroids


def _typical_area(stats_list: Iterable[np.ndarray]) -> float:
    areas = np.concatenate([stats[1:, cv2.CC_STAT_AREA] for stats in stats_list] or [np.zeros(0)])
    areas = areas[areas >= 40]
    if areas.size == 0:
        return 0.0
    # The most common piece size: cells outnumber crumbs and merges.
    logs = np.log(areas.astype(np.float64))
    bins = np.floor(logs / 0.1).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    best = values[int(np.argmax(counts))]
    return float(np.median(areas[np.abs(bins - best) <= 1]))


def _clean_centroids(stats: np.ndarray, centroids: np.ndarray, area: float, cfg: MemoryMapConfig, shape) -> np.ndarray:
    if area <= 0.0 or len(stats) <= 1:
        return np.zeros((0, 2))
    s = stats[1:]
    a = s[:, cv2.CC_STAT_AREA]
    rows, cols = shape
    touches = (s[:, 0] <= 0) | (s[:, 1] <= 0) | (s[:, 0] + s[:, 2] >= cols) | (s[:, 1] + s[:, 3] >= rows)
    keep = (a >= cfg.clean_area[0] * area) & (a <= cfg.clean_area[1] * area) & ~touches
    return centroids[1:][keep]


def estimate_pitch(masks: Iterable[np.ndarray], config: MemoryMapConfig | None = None) -> Pitch | None:
    """Lattice pitch from a few masks: the usual distance to the next cell in a row and in a column,
    refined by a line fit of cell positions against their site numbers."""

    cfg = config or MemoryMapConfig()
    pts_all: list[np.ndarray] = []
    dx_all: list[np.ndarray] = []
    dy_all: list[np.ndarray] = []
    for mask in masks:
        binary = binarize_mask(mask)
        _labels, stats, centroids = _components(binary)
        area = _typical_area([stats])
        pts = _clean_centroids(stats, centroids, area, cfg, binary.shape)
        if len(pts) < 8:
            continue
        pts_all.append(pts)
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        _d, idx = tree.query(pts, k=min(9, len(pts)))
        offsets = pts[idx[:, 1:]] - pts[:, None, :]
        ox, oy = np.abs(offsets[..., 0]).ravel(), np.abs(offsets[..., 1]).ravel()
        dx_all.append(ox[(oy < 0.25 * np.maximum(ox, 1)) & (ox > 2)])
        dy_all.append(oy[(ox < 0.25 * np.maximum(oy, 1)) & (oy > 2)])
    if not dx_all:
        return None
    dx, dy = np.concatenate(dx_all), np.concatenate(dy_all)
    if dx.size < 8 or dy.size < 8:
        return None

    def smallest_mode(values: np.ndarray) -> float:
        low = np.percentile(values, 5)
        near = values[values <= 1.35 * low] if np.any(values <= 1.35 * low) else values
        return float(np.median(near))

    px, py = smallest_mode(dx), smallest_mode(dy)
    # Refine: positions against site numbers along each axis (slope = pitch).
    refined = []
    for pitch, axis in ((px, 0), (py, 1)):
        slopes = []
        for pts in pts_all:
            v = pts[:, axis]
            phase = _circular_mean(v, pitch)
            index = np.round((v - phase) / pitch)
            if np.ptp(index) >= 3:
                slope, _intercept = np.polyfit(index, v, 1)
                if abs(slope / pitch - 1.0) < 0.05:
                    slopes.append(slope)
        refined.append(float(np.median(slopes)) if slopes else pitch)
    return Pitch(refined[0], refined[1])


def _circular_mean(values: np.ndarray, period: float) -> float:
    angles = 2.0 * np.pi * np.asarray(values, dtype=np.float64) / period
    return float((np.angle(np.mean(np.exp(1j * angles))) % (2.0 * np.pi)) * period / (2.0 * np.pi))


def _circular_diff(a: np.ndarray | float, b: float, period: float) -> np.ndarray:
    d = (np.asarray(a, dtype=np.float64) - b) % period
    return np.minimum(d, period - d)


def _phase_groups(points: np.ndarray, pitch: Pitch, cfg: MemoryMapConfig) -> list[tuple[float, float]]:
    """Lattice phases present among the cells: one per block shift, the biggest first."""

    if len(points) == 0:
        return []
    remaining = np.ones(len(points), dtype=bool)
    groups: list[tuple[float, float]] = []
    tol_x, tol_y = cfg.phase_tolerance * pitch.x, cfg.phase_tolerance * pitch.y
    minimum = max(cfg.min_group_cells, int(cfg.min_group_share * len(points)))
    px_all, py_all = points[:, 0] % pitch.x, points[:, 1] % pitch.y
    while np.count_nonzero(remaining) >= minimum:
        rest = np.flatnonzero(remaining)
        # Densest phase among the rest: the cell with the most others within the tolerance.
        sample = rest if len(rest) <= 400 else rest[np.linspace(0, len(rest) - 1, 400).astype(int)]
        best, best_count = None, 0
        for index in sample:
            near = (_circular_diff(px_all[rest], px_all[index], pitch.x) <= tol_x) & (
                _circular_diff(py_all[rest], py_all[index], pitch.y) <= tol_y
            )
            count = int(np.count_nonzero(near))
            if count > best_count:
                best, best_count = index, count
        if best is None or best_count < minimum:
            break
        phase_x, phase_y = px_all[best], py_all[best]
        seed = rest[
            (_circular_diff(px_all[rest], phase_x, pitch.x) <= tol_x) & (_circular_diff(py_all[rest], phase_y, pitch.y) <= tol_y)
        ]
        members = seed
        for _ in range(2):
            phase_x, phase_y = _circular_mean(points[members, 0], pitch.x), _circular_mean(points[members, 1], pitch.y)
            refined = rest[
                (_circular_diff(px_all[rest], phase_x, pitch.x) <= tol_x)
                & (_circular_diff(py_all[rest], phase_y, pitch.y) <= tol_y)
            ]
            if refined.size:
                members = refined
        # Every round takes at least the cells found first, so the loop always ends.
        remaining[seed] = False
        remaining[members] = False
        groups.append((phase_x, phase_y))
        if len(groups) >= cfg.max_groups:
            break
    return groups


# --- Sites of a frame ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrameSites:
    """Lattice sites of one frame: centres in frame pixels, their state and phase group."""

    frame_id: str
    shape: tuple[int, int]
    x: np.ndarray
    y: np.ndarray
    state: np.ndarray
    group: np.ndarray
    phases: tuple[tuple[float, float], ...] = ()

    @property
    def count(self) -> int:
        return int(len(self.x))

    def edge_distance(self) -> np.ndarray:
        rows, cols = self.shape
        return np.minimum.reduce([self.x, self.y, cols - 1 - self.x, rows - 1 - self.y])


def _empty_sites(frame_id: str, shape: tuple[int, int]) -> FrameSites:
    zeros = np.zeros(0)
    return FrameSites(frame_id, shape, zeros, zeros, np.zeros(0, np.uint8), np.zeros(0, np.int16))


def read_frame_sites(
    ones: np.ndarray | None,
    zeros: np.ndarray | None,
    pitch: Pitch,
    *,
    frame_id: str = "",
    defect_boxes: Sequence[tuple[int, int, int, int]] = (),
    config: MemoryMapConfig | None = None,
) -> FrameSites:
    """Sites of one frame from one or two masks (ones, zeros; either may be missing)."""

    cfg = config or MemoryMapConfig()
    layers = []
    shape = None
    for mask in (ones, zeros):
        if mask is None:
            layers.append(None)
            continue
        binary = binarize_mask(mask)
        shape = binary.shape
        layers.append((binary, *_components(binary)))
    if shape is None:
        raise ValueError("a frame needs at least one mask")
    rows, cols = shape
    area = _typical_area([layer[2] for layer in layers if layer is not None])
    clean = [
        _clean_centroids(layer[2], layer[3], area, cfg, shape) for layer in layers if layer is not None
    ]
    points = np.concatenate(clean) if clean else np.zeros((0, 2))
    phases = _phase_groups(points, pitch, cfg)
    if not phases:
        return _empty_sites(frame_id, shape)

    xs, ys, gs = [], [], []
    supports: list[tuple[float, float, np.ndarray]] = []
    totals: list[int] = []
    tol = cfg.centre_tolerance
    for gi, (phase_x, phase_y) in enumerate(phases):
        n_cols = int(np.floor((cols - 1 - phase_x) / pitch.x)) + 1
        n_rows = int(np.floor((rows - 1 - phase_y) / pitch.y)) + 1
        occupied = np.zeros((n_rows, n_cols), np.uint8)
        for pts in clean:
            if not len(pts):
                continue
            fc, fr = (pts[:, 0] - phase_x) / pitch.x, (pts[:, 1] - phase_y) / pitch.y
            c, r = np.round(fc).astype(int), np.round(fr).astype(int)
            ok = (np.abs(fc - c) <= tol) & (np.abs(fr - r) <= tol) & (c >= 0) & (c < n_cols) & (r >= 0) & (r < n_rows)
            occupied[r[ok], c[ok]] = 1
        if not occupied.any():
            continue
        pad = cfg.close_sites
        kernel = np.ones((cfg.close_sites, cfg.close_sites), np.uint8)
        padded = np.pad(occupied, pad)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
        # Holes enclosed by the block are sites too (a long run of one value with one network).
        outside = closed.copy()
        flood = np.zeros((outside.shape[0] + 2, outside.shape[1] + 2), np.uint8)
        cv2.floodFill(outside, flood, (0, 0), 2)
        closed = ((closed == 1) | (outside == 0)).astype(np.uint8)[pad:-pad, pad:-pad]
        # Memory blocks are rectangular: a block fills its box. With one network the zeros on a
        # block's edge have no cell to show them; the box brings them back. A part with few clean
        # cells, or cells spread thin over its box, is periphery and is dropped.
        n_parts, part_labels, part_stats, _c = cv2.connectedComponentsWithStats(closed, connectivity=8)
        blocks = np.zeros_like(closed)
        for part in range(1, n_parts):
            x0, y0 = part_stats[part, cv2.CC_STAT_LEFT], part_stats[part, cv2.CC_STAT_TOP]
            w, h = part_stats[part, cv2.CC_STAT_WIDTH], part_stats[part, cv2.CC_STAT_HEIGHT]
            cells = int(np.count_nonzero(occupied[y0 : y0 + h, x0 : x0 + w][part_labels[y0 : y0 + h, x0 : x0 + w] == part]))
            # A block cut by the frame edge may be a thin strip here and whole in the next frame.
            cut = x0 == 0 or y0 == 0 or x0 + w >= closed.shape[1] or y0 + h >= closed.shape[0]
            least = cfg.min_edge_block_cells if cut else cfg.min_block_cells
            if cells < least or cells < cfg.min_block_density * w * h:
                continue
            # A stray cell next to the block (periphery) stretches the box by a line; edge lines
            # with far fewer cells than the block are cut off.
            while w > 1 and h > 1:
                box = occupied[y0 : y0 + h, x0 : x0 + w]
                limit = cfg.edge_trim * float(box.mean())
                # A short line says too little about itself to be cut.
                rows_ok, cols_ok = w >= cfg.edge_trim_sites, h >= cfg.edge_trim_sites
                if rows_ok and box[0].mean() < limit:
                    y0, h = y0 + 1, h - 1
                elif rows_ok and box[-1].mean() < limit:
                    h -= 1
                elif cols_ok and box[:, 0].mean() < limit:
                    x0, w = x0 + 1, w - 1
                elif cols_ok and box[:, -1].mean() < limit:
                    w -= 1
                else:
                    break
            blocks[y0 : y0 + h, x0 : x0 + w] = 1
        closed = blocks
        r_idx, c_idx = np.nonzero(closed)
        xs.append(phase_x + c_idx * pitch.x)
        ys.append(phase_y + r_idx * pitch.y)
        gs.append(np.full(len(r_idx), gi, np.int16))
        # Clean cells of this group around each of its sites (a window of a few sites).
        win = 2 * cfg.owner_sites + 1
        supports.append((phase_x, phase_y, cv2.boxFilter(occupied.astype(np.float32), -1, (win, win), normalize=False)))
        totals.append(int(occupied.sum()))
    if not xs:
        return _empty_sites(frame_id, shape)
    x, y, group = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    if len(supports) > 1:
        # Where boxes of two phase groups overlap, a place belongs to the group whose cells are
        # around it (more of them; the bigger group on a tie): the other group's sites there fall
        # between real cells.
        support = np.zeros((len(supports), len(x)), np.float32)
        for h, (phase_x, phase_y, grid) in enumerate(supports):
            c = np.round((x - phase_x) / pitch.x).astype(int)
            r = np.round((y - phase_y) / pitch.y).astype(int)
            inside = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
            support[h, inside] = grid[r[inside], c[inside]]
        support += np.asarray(totals, np.float32)[:, None] * 1.0e-6
        keep = support.argmax(axis=0) == group
        x, y, group = x[keep], y[keep], group[keep]
    xi = np.clip(np.round(x).astype(int), 0, cols - 1)
    yi = np.clip(np.round(y).astype(int), 0, rows - 1)

    painted = []
    defect = np.zeros(len(x), bool)
    partial_painted = np.zeros(len(x), bool)
    conductor = np.zeros(len(x), bool)
    for layer in layers:
        if layer is None:
            painted.append(None)
            continue
        _binary, labels, stats, _centroids = layer
        label = labels[yi, xi]
        hit = label > 0
        painted.append(hit)
        if not hit.any():
            continue
        # A piece over several sites is merged cells; a small one on a site is a fragment.
        sites_per_label = np.bincount(label[hit], minlength=len(stats))
        s = stats[label]
        touches = (s[:, 0] <= 0) | (s[:, 1] <= 0) | (s[:, 0] + s[:, 2] >= cols) | (s[:, 1] + s[:, 3] >= rows)
        partial_painted |= hit & touches
        conductor |= hit & (s[:, cv2.CC_STAT_AREA] > cfg.conductor_cells * max(area, 1.0))
        merged = hit & (sites_per_label[label] > 1) & ~touches
        fragment = hit & (s[:, cv2.CC_STAT_AREA] < cfg.fragment_area * area) & ~touches
        defect |= merged | fragment
    p_one = painted[0] if painted[0] is not None else np.zeros(len(x), bool)
    p_zero = painted[1] if painted[1] is not None else np.zeros(len(x), bool)
    state = np.full(len(x), EMPTY, np.uint8)
    state[p_one & ~p_zero] = ONE
    state[p_zero & ~p_one] = ZERO
    state[p_one & p_zero] = CONFLICT
    for bx, by, bw, bh in defect_boxes:
        defect |= (x >= bx) & (x < bx + bw) & (y >= by) & (y < by + bh) & (p_one | p_zero)
    state[defect] = DEFECT
    if layers[0] is not None and layers[1] is not None:
        # A cell split between the networks: one paints the site centre, the other a few pixels
        # from it (the rest of the same cell; a neighbour cell is much farther). Both see a cell
        # there, as with a cell painted by both: a conflict, even where each half alone reads as a
        # fragment of a cell.
        reach = max(1, int(round(0.12 * float(np.sqrt(max(area, 1.0))))))
        kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
        near_one = (cv2.dilate(layers[0][0].astype(np.uint8), kernel) > 0)[yi, xi]
        near_zero = (cv2.dilate(layers[1][0].astype(np.uint8), kernel) > 0)[yi, xi]
        state[(p_one & near_zero) | (p_zero & near_one)] = CONFLICT
    # Cut by the frame: a painted cell touching the edge, or an empty site close to it.
    near_edge = np.minimum.reduce([x, y, cols - 1 - x, rows - 1 - y]) < cfg.edge_margin * min(pitch.x, pitch.y)
    state[(partial_painted & ~conductor) | ((state == EMPTY) & near_edge)] = PARTIAL
    # Sites on a conductor are not memory sites at all.
    keep = ~conductor
    return FrameSites(frame_id, shape, x[keep], y[keep], state[keep], group[keep], tuple(phases))


# --- Seams --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Seam:
    """Two neighbour frames: how B lies relative to A (B's pixel = A's pixel - offset), and how sure."""

    a: int
    b: int
    kind: str  # "right" or "down"
    status: str
    offset: tuple[float, float] = (0.0, 0.0)
    agreement: float = 0.0
    compared: int = 0
    lead: float = 0.0


def match_frames(a: FrameSites, b: FrameSites, kind: str, pitch: Pitch, config: MemoryMapConfig | None = None, *, ia: int = 0, ib: int = 1) -> Seam:
    """Best lattice translation of B onto A at a right or bottom seam, by the states of shared sites."""

    from scipy.spatial import cKDTree

    cfg = config or MemoryMapConfig()
    # A defect mark is a note over the value, made frame by frame (a neighbour may see the same cell
    # whole and unmarked): like cells cut by the edge, such sites are not compared.
    known_a = (a.state != PARTIAL) & (a.state != DEFECT)
    known_b = (b.state != PARTIAL) & (b.state != DEFECT)
    if np.count_nonzero(known_a) < cfg.min_compared or np.count_nonzero(known_b) < cfg.min_compared:
        return Seam(ia, ib, kind, SEAM_EMPTY)
    rows, cols = a.shape
    over = cfg.max_overlap_sites
    shift = cfg.max_shift_sites
    if kind == "right":
        lo = np.array([cols - over * pitch.x, -shift * pitch.y])
        hi = np.array([cols + 0.5 * pitch.x, shift * pitch.y])
    else:
        lo = np.array([-shift * pitch.x, rows - over * pitch.y])
        hi = np.array([shift * pitch.x, rows + 0.5 * pitch.y])
    # Only the strips that can overlap take part: A's edge and B's opposite edge.
    reach_x = (over + 0.5) * pitch.x
    reach_y = (over + 0.5) * pitch.y
    if kind == "right":
        band_a = known_a & (a.x >= cols - reach_x)
        band_b = known_b & (b.x < reach_x)
    else:
        band_a = known_a & (a.y >= rows - reach_y)
        band_b = known_b & (b.y < reach_y)
    if np.count_nonzero(band_a) < cfg.min_compared or np.count_nonzero(band_b) < cfg.min_compared:
        return Seam(ia, ib, kind, SEAM_EMPTY)

    def phases_in(sites: FrameSites, band: np.ndarray) -> list[tuple[float, float]]:
        # Phases with sites in the strip, the most populated first (noise groups drop out).
        counts = np.bincount(sites.group[band].astype(np.int64), minlength=len(sites.phases))
        order = [g for g in np.argsort(-counts) if counts[g] >= max(4, 0.1 * counts.max())]
        return [sites.phases[g] for g in order[:3]]

    # Lattice translations that put a phase of B on a phase of A, inside the window; the same
    # translation reached through two phase pairs is tried once.
    candidates = np.zeros((0, 2))
    for pa in phases_in(a, band_a):
        for pb in phases_in(b, band_b):
            base = np.array([(pa[0] - pb[0]) % pitch.x, (pa[1] - pb[1]) % pitch.y])
            m = np.arange(np.ceil((lo[0] - base[0]) / pitch.x), np.floor((hi[0] - base[0]) / pitch.x) + 1)
            n = np.arange(np.ceil((lo[1] - base[1]) / pitch.y), np.floor((hi[1] - base[1]) / pitch.y) + 1)
            grid = np.stack(
                [np.repeat(base[0] + m * pitch.x, len(n)), np.tile(base[1] + n * pitch.y, len(m))], axis=1
            )
            if min(pitch.x, pitch.y) > 2.0:
                # Translations of one phase pair are whole pitches apart: only those already found
                # through another pair can be the same one.
                same = (np.abs(grid[:, None, 0] - candidates[None, :, 0]) <= 2.0) & (
                    np.abs(grid[:, None, 1] - candidates[None, :, 1]) <= 2.0
                )
                candidates = np.concatenate([candidates, grid[~same.any(axis=1)]])
            else:
                for t in grid:
                    if not np.any((np.abs(t[0] - candidates[:, 0]) <= 2.0) & (np.abs(t[1] - candidates[:, 1]) <= 2.0)):
                        candidates = np.concatenate([candidates, t[None]])
    if not len(candidates):
        return Seam(ia, ib, kind, SEAM_EMPTY)
    tree = cKDTree(np.stack([a.x[band_a], a.y[band_a]], axis=1))
    state_a = a.state[band_a]
    bx, by, state_b = b.x[band_b], b.y[band_b], b.state[band_b]
    radius = cfg.centre_tolerance * min(pitch.x, pitch.y)
    # Every translation at once, one query of the tree for all of them. B's pixel (x, y) is A's
    # pixel (x + tx, y + ty), added in the sites' own precision as a single translation would be.
    moved_x = bx[None, :] + candidates[:, 0].astype(bx.dtype)[:, None]
    moved_y = by[None, :] + candidates[:, 1].astype(by.dtype)[:, None]
    inside = (moved_x >= 0) & (moved_x < cols) & (moved_y >= 0) & (moved_y < rows)
    if not inside.any():
        return Seam(ia, ib, kind, SEAM_EMPTY)
    owner = np.nonzero(inside)[0]
    dist, idx = tree.query(np.stack([moved_x[inside], moved_y[inside]], axis=1), distance_upper_bound=radius)
    found = np.isfinite(dist)
    same_state = state_a[idx[found]] == np.broadcast_to(state_b, inside.shape)[inside][found]
    compared_all = np.bincount(owner[found], minlength=len(candidates))
    agreeing_all = np.bincount(owner[found], weights=same_state, minlength=len(candidates))
    scored = []
    for index in np.flatnonzero(inside.any(axis=1)):
        compared = int(compared_all[index])
        if compared < cfg.min_compared:
            continue
        # The share of agreeing sites, as the mean of their equality is (a sum of whole counts).
        scored.append((float(agreeing_all[index] / compared), compared, (float(candidates[index, 0]), float(candidates[index, 1]))))
    if not scored:
        return Seam(ia, ib, kind, SEAM_EMPTY)
    # Agreement decides: a wrong translation compares as many sites or more (a wider overlap),
    # but matches only by chance (about p^2 + (1-p)^2 of them).
    scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    agree, compared, (tx, ty) = scored[0]
    # The runner-up is another translation, not the same one reached through another phase pair.
    apart = 0.5 * min(pitch.x, pitch.y)
    second = next(
        (entry[0] for entry in scored[1:] if np.hypot(entry[2][0] - tx, entry[2][1] - ty) > apart), 0.0
    )
    lead = agree - second
    if agree < cfg.min_agreement:
        status = SEAM_FAILED
    elif lead < cfg.min_lead:
        status = SEAM_AMBIGUOUS
    else:
        status = SEAM_BITS
    return Seam(ia, ib, kind, status, (tx, ty), agree, compared, lead)



def _read_mask(path: str) -> np.ndarray | None:
    if not path:
        return None
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


