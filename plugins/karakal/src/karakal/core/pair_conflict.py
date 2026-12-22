"""Conflict of two networks that paint mutually exclusive cell classes («ones» and «zeros»).

One network paints the ones cells of a frame, the other its zero cells. A place both paint is an
error. Every overlap blob is measured against the two cells it lies in: its share is the blob area
over the smaller of those cells. Two neighbours touching by their edges give a thin blob with a tiny
share; one cell painted by both networks gives a share near 1.

A cell can also be split between the networks without any overlap: one paints a part of it, the
other the rest. Both networks then see a cell there, which is the same error. Such a pair is a
part of a cell from each network, touching or a few pixels apart, that together have the size of
one cell (the frame's typical cell, which both networks draw alike). Whole neighbour cells of the two
classes never qualify: together they are wider than a cell. Its area is the smaller part, its share
that part over the typical cell, so the same thresholds hide specks along a cell's edge.

The run keeps every blob down to a small floor, with its area and share. The operator's minimum
area and share only hide blobs afterwards (:func:`filter_class_conflicts`), so changing them needs
no new run. Both masks are binarised by the same policy as the cell analysis of a layer.

A piece its own layer calls debris (with the layer's bank) makes no conflict, split cells included:
it stays in the debris of that layer. The verdict comes from the layer's finished result of the frame when there is one
(:func:`layer_verdicts`), else the pair classifies the layer itself.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from . import error_classes as ec
from . import grid_anomaly
from .cache_utils import atomic_pickle_dump
from .cell_error_analysis import CellErrorConfig, layer_piece_classes
from .grid_anomaly import (
    CONTOUR_AREA_FEATURE,
    GridCellAnalysisResult,
    GridDamageSeverityThresholds,
    GridFrameAnalysisResult,
    _damage_score,
)
from .grid_packed import PackedFeatures
from .mask_normalization import binarize_mask
from .normal_bank import NormalBank

try:
    import cv2
except Exception:  # pragma: no cover - OpenCV is optional at runtime
    cv2 = None

_LOGGER = logging.getLogger(__name__)

CONFLICT_REASON = "class_conflict"
# Result layer of a pair in the worker output and in the stored payloads.
PAIR_CONFLICT_LAYER = "conflict"
CONFLICT_ALGORITHM_VERSION = "pair_class_conflict.v6"
# Display defaults: a conflict is at least this many pixels and this share of the smaller cell.
CONFLICT_MIN_AREA_PX = 6
CONFLICT_MIN_CELL_SHARE = 0.10
# The run keeps blobs down to this size; the display thresholds never go below it.
CONFLICT_ANALYSIS_FLOOR_PX = 2
CONFLICT_AREA_FEATURE = "conflict_area_px"
CONFLICT_SHARE_FEATURE = "conflict_cell_share"
# 1.0 on a cell split between the networks (no overlap), absent on an overlap.
CONFLICT_SPLIT_FEATURE = "conflict_split"
# Split cells: the parts are this close (pixels), each at most this share of the typical cell, and
# together within this share of its sides and of its area.
SPLIT_GAP_PX = 3
SPLIT_PART_MAX_AREA = 0.85
SPLIT_UNION_MAX_SIDE = 1.25
# ... and spanning at least this share of both sides: two crumbs of conductor grain side by side
# are no cell.
SPLIT_UNION_MIN_SIDE = 0.75
SPLIT_UNION_AREA = (0.55, 1.40)
# The typical cell needs this many cell-like pieces in the frame.
TYPICAL_MIN_PIECES = 5
# Boxes of the two cells the blob lies in (x, y, width, height of the ones and the zeros cell).
CONFLICT_CELL_BOX_FEATURES = (
    ("ones_cell_x", "ones_cell_y", "ones_cell_w", "ones_cell_h"),
    ("zeros_cell_x", "zeros_cell_y", "zeros_cell_w", "zeros_cell_h"),
)

_PAIR_KEY_PREFIX = "pair::"
# Two networks of one cell class (core/pair_agreement.py): the same pipeline, another kind of finding.
_AGREEMENT_KEY_PREFIX = "same::"


def pair_key(ones_model_id: str, zeros_model_id: str) -> str:
    """Matrix selection key of a ones/zeros pair."""

    return f"{_PAIR_KEY_PREFIX}{ones_model_id}::{zeros_model_id}"


def agreement_key(first_model_id: str, second_model_id: str) -> str:
    """Matrix selection key of a pair of networks of one cell class."""

    return f"{_AGREEMENT_KEY_PREFIX}{first_model_id}::{second_model_id}"


def is_agreement_key(value: object) -> bool:
    return str(value or "").startswith(_AGREEMENT_KEY_PREFIX) and parse_pair_key(value) is not None


def parse_pair_key(value: object) -> tuple[str, str] | None:
    """The two model ids of a pair key of any kind, None for anything else."""

    text = str(value or "")
    prefix = next((item for item in (_PAIR_KEY_PREFIX, _AGREEMENT_KEY_PREFIX) if text.startswith(item)), None)
    if prefix is None:
        return None
    parts = text[len(prefix) :].split("::")
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0], parts[1]


@dataclass(frozen=True, slots=True)
class ConflictThresholds:
    min_area_px: int = CONFLICT_MIN_AREA_PX
    min_cell_share: float = CONFLICT_MIN_CELL_SHARE

    def normalized(self) -> "ConflictThresholds":
        return ConflictThresholds(
            min_area_px=max(CONFLICT_ANALYSIS_FLOOR_PX, int(self.min_area_px)),
            min_cell_share=float(np.clip(float(self.min_cell_share), 0.0, 1.0)),
        )


def _empty_result(frame_id: str, frame_path: str, width: int, height: int, cells: int = 0) -> GridFrameAnalysisResult:
    return GridFrameAnalysisResult(
        frame_id=str(frame_id or ""),
        frame_path=str(frame_path or ""),
        image_width=int(width),
        image_height=int(height),
        grid_rows=0,
        grid_cols=0,
        total_expected_cells=int(cells),
        detected_cells=int(cells),
        normal_cells=int(cells),
        suspicious_cells=0,
        broken_cells=0,
        missing_cells=0,
        artifact_cells=0,
        damage_score=0.0,
        severity_level="OK",
        grid_detected=True,
        per_cell_results=(),
        component_count=int(cells),
    )


def _is_contour_jitter(
    conflict_roi: np.ndarray,
    union_boundary_roi: np.ndarray,
    *,
    area: int,
    width: int,
    height: int,
) -> bool:
    """A hairline fringe along the edge of the two masks is contour jitter, not a class clash."""

    if area <= 0 or width <= 0 or height <= 0:
        return True
    min_side = min(int(width), int(height))
    max_side = max(int(width), int(height))
    # Strips 1–2 px thick are jitter even when they fill their box.
    if min_side <= 2 and max_side >= 6:
        return True
    if min_side <= 3 and max_side >= 8 and float(area) <= 0.45 * float(width * height):
        return True
    if min_side <= 2 and area <= 24:
        return True
    boundary = np.asarray(union_boundary_roi, dtype=bool)
    conflict = np.asarray(conflict_roi, dtype=bool)
    if not np.any(conflict):
        return True
    if np.any(boundary):
        overlap = float(np.count_nonzero(conflict & boundary)) / float(max(1, area))
        if overlap >= 0.62 and min_side <= 5:
            return True
        if overlap >= 0.78 and area <= 40:
            return True
    return False


def _box(stats: np.ndarray, index: int) -> tuple[int, int, int, int]:
    return (
        int(stats[index, cv2.CC_STAT_LEFT]),
        int(stats[index, cv2.CC_STAT_TOP]),
        int(stats[index, cv2.CC_STAT_WIDTH]),
        int(stats[index, cv2.CC_STAT_HEIGHT]),
    )


def _owner_cell(
    labels: np.ndarray, stats: np.ndarray, component: np.ndarray, x: int, y: int
) -> tuple[int, tuple[int, int, int, int], int]:
    """Area, box and label of the cell holding most of the blob pixels (label 0: none)."""

    height, width = component.shape
    owners = labels[y : y + height, x : x + width][component]
    owners = owners[owners > 0]
    if owners.size == 0:
        return 0, (x, y, width, height), 0
    index = int(np.bincount(owners).argmax())
    return int(stats[index, cv2.CC_STAT_AREA]), _box(stats, index), index


def _typical_cell(*all_stats: np.ndarray) -> tuple[float, float, float] | None:
    """(width, height, area) of the frame's usual cell from the pieces of both masks: the modal area
    on a log scale, then the medians of the pieces around it. None with too few pieces."""

    rows = np.concatenate([stats[1:] for stats in all_stats if len(stats) > 1]) if any(len(s) > 1 for s in all_stats) else None
    if rows is None:
        return None
    areas = rows[:, cv2.CC_STAT_AREA].astype(np.float64)
    keep = areas >= 20
    if np.count_nonzero(keep) < TYPICAL_MIN_PIECES:
        return None
    rows, areas = rows[keep], areas[keep]
    bins = np.floor(np.log(areas) / 0.15).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    mode = values[int(np.argmax(counts))]
    near = np.abs(bins - mode) <= 1
    if np.count_nonzero(near) < TYPICAL_MIN_PIECES:
        return None
    return (
        float(np.median(rows[near, cv2.CC_STAT_WIDTH])),
        float(np.median(rows[near, cv2.CC_STAT_HEIGHT])),
        float(np.median(areas[near])),
    )


def _split_cells(
    ones: tuple[np.ndarray, np.ndarray, np.ndarray],
    zeros: tuple[np.ndarray, np.ndarray, np.ndarray],
    cell: tuple[float, float, float],
    taken: set[tuple[int, int]],
    *,
    is_debris_pair: Callable[[int, int], bool] | None = None,
) -> list[dict]:
    """Cells split between the networks: a part of a cell from each, close together, one cell in size.

    ones and zeros are (labels, stats, centroids) of the two masks; taken holds (ones label, zeros
    label) pairs already reported as an overlap. Each part goes into one split at most: the pair
    whose union is closest to a whole cell wins. A pair with a part its layer calls debris is no
    split.
    """

    ones_labels, ones_stats, ones_centroids = ones
    zeros_labels, zeros_stats, zeros_centroids = zeros
    cell_w, cell_h, cell_area = cell
    rows, cols = ones_labels.shape
    part_max = SPLIT_PART_MAX_AREA * cell_area

    def partial(stats: np.ndarray) -> np.ndarray:
        area = stats[:, cv2.CC_STAT_AREA]
        flags = (area >= CONFLICT_ANALYSIS_FLOOR_PX) & (area <= part_max)
        flags[0] = False
        return flags

    zeros_partial = partial(zeros_stats)
    gap = SPLIT_GAP_PX
    kernel = np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)
    pairs: list[tuple[float, int, int]] = []
    for a in np.flatnonzero(partial(ones_stats)):
        x, y, w, h = _box(ones_stats, int(a))
        x0, y0 = max(0, x - gap), max(0, y - gap)
        x1, y1 = min(cols, x + w + gap), min(rows, y + h + gap)
        piece = (ones_labels[y0:y1, x0:x1] == a).astype(np.uint8)
        near = cv2.dilate(piece, kernel) > 0
        for b in np.unique(zeros_labels[y0:y1, x0:x1][near]):
            b = int(b)
            if b == 0 or not zeros_partial[b] or (int(a), b) in taken:
                continue
            bx, by, bw, bh = _box(zeros_stats, b)
            ux0, uy0 = min(x, bx), min(y, by)
            uw, uh = max(x + w, bx + bw) - ux0, max(y + h, by + bh) - uy0
            union_area = float(ones_stats[a, cv2.CC_STAT_AREA] + zeros_stats[b, cv2.CC_STAT_AREA])
            if uw > SPLIT_UNION_MAX_SIDE * cell_w or uh > SPLIT_UNION_MAX_SIDE * cell_h:
                continue
            if uw < SPLIT_UNION_MIN_SIDE * cell_w or uh < SPLIT_UNION_MIN_SIDE * cell_h:
                continue
            if not SPLIT_UNION_AREA[0] * cell_area <= union_area <= SPLIT_UNION_AREA[1] * cell_area:
                continue
            pairs.append((abs(union_area / cell_area - 1.0), int(a), b))
    if pairs and is_debris_pair is not None:
        pairs = [entry for entry in pairs if not is_debris_pair(entry[1], entry[2])]
    found: list[dict] = []
    used_ones: set[int] = set()
    used_zeros: set[int] = set()
    for _closeness, a, b in sorted(pairs):
        if a in used_ones or b in used_zeros:
            continue
        used_ones.add(a)
        used_zeros.add(b)
        area_a, area_b = int(ones_stats[a, cv2.CC_STAT_AREA]), int(zeros_stats[b, cv2.CC_STAT_AREA])
        box_a, box_b = _box(ones_stats, a), _box(zeros_stats, b)
        ux0, uy0 = min(box_a[0], box_b[0]), min(box_a[1], box_b[1])
        ux1 = max(box_a[0] + box_a[2], box_b[0] + box_b[2])
        uy1 = max(box_a[1] + box_a[3], box_b[1] + box_b[3])
        union = (ones_labels[uy0:uy1, ux0:ux1] == a) | (zeros_labels[uy0:uy1, ux0:ux1] == b)
        points = cv2.findNonZero(union.astype(np.uint8))
        hull = cv2.convexHull(points).reshape(-1, 2) if points is not None else np.zeros((0, 2), int)
        centroid = (
            (ones_centroids[a] * area_a + zeros_centroids[b] * area_b) / float(max(1, area_a + area_b))
        )
        found.append(
            {
                "bbox": (ux0, uy0, ux1 - ux0, uy1 - uy0),
                "centroid": (float(centroid[0]), float(centroid[1])),
                "area": min(area_a, area_b),
                "share": min(1.0, float(min(area_a, area_b)) / max(1.0, cell_area)),
                "boxes": (box_a, box_b),
                "outline": tuple((int(px) + ux0, int(py) + uy0) for px, py in hull),
                "contour_id": int(a),
            }
        )
    return found


def _conflict_cell(
    index: int,
    *,
    bbox: tuple[int, int, int, int],
    centroid: tuple[float, float],
    contour_id: int,
    area: int,
    share: float,
    boxes: tuple[tuple[int, int, int, int], tuple[int, int, int, int]],
    outline: tuple[tuple[int, int], ...],
    split: bool,
) -> GridCellAnalysisResult:
    features = [(CONFLICT_AREA_FEATURE, float(area)), (CONFLICT_SHARE_FEATURE, float(min(1.0, share)))]
    for names, box in zip(CONFLICT_CELL_BOX_FEATURES, boxes):
        features.extend((name, float(value)) for name, value in zip(names, box))
    if split:
        features.append((CONFLICT_SPLIT_FEATURE, 1.0))
    # A split takes about half a cell from each side: it scores as an overlap of twice its share.
    weight = min(1.0, (2.0 if split else 1.0) * share)
    return GridCellAnalysisResult(
        row=index,
        col=0,
        bbox=bbox,
        centroid=centroid,
        contour_id=int(contour_id),
        status="broken",
        score=float(min(1.0, 0.7 + 0.3 * weight)),
        reasons=(CONFLICT_REASON,),
        feature_snapshot=tuple(features),
        outline=outline,
    )


def _blob_outline(component: np.ndarray, x: int, y: int) -> tuple[tuple[int, int], ...]:
    contours, _hierarchy = cv2.findContours(
        np.asarray(component, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return ()
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    return tuple((int(px) + x, int(py) + y) for px, py in contour)


# Reason types a layer result must keep for its records to tell debris: with one of them switched
# off, records of broken cells are dropped and look like dropped debris.
_VERDICT_REASON_TYPES = frozenset({"small_artifact", "broken_geometry", "merged_contour"})


@dataclass(frozen=True, slots=True)
class LayerVerdicts:
    """What the check of a layer said about the pieces of one frame: enough to tell its debris
    without classifying the frame again. Rows are (x, y, width, height, area) in frame pixels."""

    frame_path: str
    # Pieces the layer calls debris.
    debris: np.ndarray
    # Other single pieces of the result smaller than ``min_area``.
    small: np.ndarray
    # Cells split by the layer's network: the box and the area of all their parts.
    splits: np.ndarray
    # The result has no record of debris smaller than this (the operator's debris size).
    min_area: int


def _feature(cell: GridCellAnalysisResult, name: str) -> float | None:
    snapshot = cell.feature_snapshot
    if isinstance(snapshot, PackedFeatures):
        return snapshot.value(name)
    return dict(snapshot or ()).get(name)


def _rows(values: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    return np.asarray(values, dtype=np.int32).reshape(-1, 5)


def layer_verdicts(
    result: object,
    *,
    mask_path: str | Path,
    min_area_px: int,
    reason_types: object = None,
) -> LayerVerdicts | None:
    """The debris verdicts in a layer's finished result of a frame (analysed with the bank of normal
    cells the pair uses), or None when the result cannot tell them exactly and the pair classifies
    the layer itself: another mask, no bank, normal cells left out (a saved project), conductor
    zones (pieces in them have no record of their own), or a broken-cell type switched off.

    ``min_area_px`` is the debris size the result was narrowed to; ``reason_types`` its enabled
    defect types (None: all).
    """

    if not isinstance(result, GridFrameAnalysisResult) or not result.grid_detected or result.cells_trimmed:
        return None
    if str(result.frame_path) != str(Path(mask_path)):
        return None
    if reason_types is not None and not _VERDICT_REASON_TYPES <= set(reason_types):
        return None
    min_area = int(min_area_px)
    debris: list[tuple[int, int, int, int, int]] = []
    small: list[tuple[int, int, int, int, int]] = []
    splits: list[tuple[int, int, int, int, int]] = []
    for cell in result.per_cell_results or ():
        reasons = cell.reasons
        if reasons and "conductor_zone" in reasons:
            return None
        area = int(_feature(cell, CONTOUR_AREA_FEATURE) or 0)
        if not reasons and area >= min_area:
            continue
        row = (*(int(value) for value in cell.bbox), area)
        if _feature(cell, "reason:split_fragments"):
            splits.append(row)
        elif _feature(cell, "reason:not_cell_like"):
            debris.append(row)
        elif area < min_area:
            small.append(row)
    return LayerVerdicts(str(result.frame_path), _rows(debris), _rows(small), _rows(splits), min_area)


def _recorded_debris(
    verdicts: LayerVerdicts,
    stats: np.ndarray,
    label: int,
    shape: tuple[int, int],
    bank: NormalBank,
    cfg: CellErrorConfig,
) -> bool | None:
    """Whether the layer's result calls this piece debris; None when it cannot tell.

    Every piece the layer checks has a record of its own, matched by box and area (the pair labels
    the mask as the layer does), except debris below the operator's size (dropped from the result),
    the parts of a split cell (one record for all) and a cell cut by the frame that is neither
    cell-like nor small (no record at all).
    """

    area = int(stats[label, cv2.CC_STAT_AREA])
    if area < cfg.debris_min_area_px:
        return True
    box = _box(stats, label)
    row = np.asarray((*box, area), dtype=np.int32)
    if len(verdicts.debris) and bool((verdicts.debris == row).all(axis=1).any()):
        return True
    if area >= verdicts.min_area or (len(verdicts.small) and bool((verdicts.small == row).all(axis=1).any())):
        return False
    x, y, w, h = box
    for sx, sy, sw, sh, split_area in verdicts.splits:
        if not (sx <= x and sy <= y and x + w <= sx + sw and y + h <= sy + sh):
            continue
        # The parts of the split are the pieces in its box without a record of their own.
        left, top = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
        inside = (
            (left >= sx)
            & (top >= sy)
            & (left + stats[:, cv2.CC_STAT_WIDTH] <= sx + sw)
            & (top + stats[:, cv2.CC_STAT_HEIGHT] <= sy + sh)
            & (stats[:, cv2.CC_STAT_AREA] >= cfg.debris_min_area_px)
        )
        inside[0] = False
        recorded = np.concatenate([verdicts.debris, verdicts.small])
        parts = 0
        for index in np.flatnonzero(inside):
            candidate = np.asarray((*_box(stats, int(index)), int(stats[index, cv2.CC_STAT_AREA])), dtype=np.int32)
            if not (len(recorded) and bool((recorded == candidate).all(axis=1).any())):
                parts += int(stats[index, cv2.CC_STAT_AREA])
        return False if parts == int(split_area) else None
    rows, cols = shape
    margin = int(cfg.edge_margin_px)
    near_border = x <= margin or y <= margin or x + w >= cols - margin or y + h >= rows - margin
    if near_border and area >= cfg.full_min_area * bank.cell_area:
        return False
    return True


def analyze_class_conflict_masks(
    ones_mask: np.ndarray,
    zeros_mask: np.ndarray,
    *,
    frame_id: str = "",
    frame_path: str = "",
    ones_bank: NormalBank | None = None,
    zeros_bank: NormalBank | None = None,
    config: CellErrorConfig | None = None,
    ones_image: np.ndarray | None = None,
    zeros_image: np.ndarray | None = None,
    ones_verdicts: LayerVerdicts | None = None,
    zeros_verdicts: LayerVerdicts | None = None,
) -> GridFrameAnalysisResult:
    """Every blob painted by both networks, with its area and its share of the smaller cell.

    ``ones_verdicts`` / ``zeros_verdicts``: the layer's own result of this frame (same bank and
    settings); without it, or where it cannot tell, the layer is classified here.
    """

    ones = np.asarray(ones_mask, dtype=bool)
    zeros = np.asarray(zeros_mask, dtype=bool)
    if ones.shape != zeros.shape:
        raise ValueError(f"Conflict masks have different shapes: {ones.shape} vs {zeros.shape}")
    height, width = ones.shape
    if cv2 is None or not np.any(ones) or not np.any(zeros):
        return _empty_result(frame_id, frame_path, width, height)
    conflict = ones & zeros

    ones_count, ones_labels, ones_stats, ones_centroids = cv2.connectedComponentsWithStats(ones.astype(np.uint8), connectivity=8)
    zeros_count, zeros_labels, zeros_stats, zeros_centroids = cv2.connectedComponentsWithStats(zeros.astype(np.uint8), connectivity=8)
    cell_count = max(0, int(ones_count) - 1) + max(0, int(zeros_count) - 1)

    cfg = config or CellErrorConfig()
    # Each layer is classified at most once per frame, and only when a candidate needs it: a piece
    # already debris on one layer does not make the other layer be classified.
    layers = {
        0: (ones_bank if ones_bank is not None and ones_bank.ready else None, ones_image if ones_image is not None else ones),
        1: (zeros_bank if zeros_bank is not None and zeros_bank.ready else None, zeros_image if zeros_image is not None else zeros),
    }
    classes: dict[int, dict[int, int]] = {}
    if layers[0][0] is None or layers[1][0] is None:
        _LOGGER.debug(
            "Class-conflict frame %s: no ready normal bank for %s; its pieces are not checked for debris",
            frame_id or frame_path or "<unknown>",
            ", ".join(name for side, name in ((0, "ones"), (1, "zeros")) if layers[side][0] is None),
        )

    verdicts = {0: (ones_verdicts, ones_stats), 1: (zeros_verdicts, zeros_stats)}

    def _layer_debris(side: int, label: int) -> bool:
        bank, source = layers[side]
        if label <= 0 or bank is None:
            return False
        recorded, stats = verdicts[side]
        if side not in classes and recorded is not None:
            answer = _recorded_debris(recorded, stats, label, (height, width), bank, cfg)
            if answer is not None:
                return answer
        if side not in classes:
            classes[side] = layer_piece_classes(source, bank, config=cfg)
        return classes[side].get(label) == ec.DEBRIS

    def _piece_is_debris(ones_label: int, zeros_label: int) -> bool:
        order = ((1, zeros_label), (0, ones_label)) if 1 in classes and 0 not in classes else ((0, ones_label), (1, zeros_label))
        return any(_layer_debris(side, label) for side, label in order)

    findings: list[GridCellAnalysisResult] = []
    # Pairs of pieces already reported as an overlap: not reported again as a split.
    taken: set[tuple[int, int]] = set()
    if np.any(conflict):
        union = (ones | zeros).astype(np.uint8)
        union_boundary = union.astype(bool) & ~cv2.erode(union, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(conflict.astype(np.uint8), connectivity=8)
        for index in range(1, int(count)):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area < CONFLICT_ANALYSIS_FLOOR_PX:
                continue
            x = int(stats[index, cv2.CC_STAT_LEFT])
            y = int(stats[index, cv2.CC_STAT_TOP])
            bw = int(stats[index, cv2.CC_STAT_WIDTH])
            bh = int(stats[index, cv2.CC_STAT_HEIGHT])
            component = labels[y : y + bh, x : x + bw] == index
            ones_area, ones_box, ones_label = _owner_cell(ones_labels, ones_stats, component, x, y)
            zeros_area, zeros_box, zeros_label = _owner_cell(zeros_labels, zeros_stats, component, x, y)
            if _is_contour_jitter(component, union_boundary[y : y + bh, x : x + bw], area=area, width=bw, height=bh):
                continue
            taken.add((ones_label, zeros_label))
            if _piece_is_debris(ones_label, zeros_label):
                continue
            share = float(area) / float(max(1, min(ones_area or area, zeros_area or area)))
            findings.append(
                _conflict_cell(
                    len(findings),
                    bbox=(x, y, bw, bh),
                    centroid=(float(centroids[index][0]), float(centroids[index][1])),
                    contour_id=index,
                    area=area,
                    share=share,
                    boxes=(ones_box, zeros_box),
                    outline=_blob_outline(component, x, y),
                    split=False,
                )
            )
    cell = _typical_cell(ones_stats, zeros_stats)
    if cell is not None:
        for split in _split_cells(
            (ones_labels, ones_stats, ones_centroids),
            (zeros_labels, zeros_stats, zeros_centroids),
            cell,
            taken,
            is_debris_pair=_piece_is_debris,
        ):
            findings.append(
                _conflict_cell(
                    len(findings),
                    bbox=split["bbox"],
                    centroid=split["centroid"],
                    contour_id=split["contour_id"],
                    area=split["area"],
                    share=split["share"],
                    boxes=split["boxes"],
                    outline=split["outline"],
                    split=True,
                )
            )
    if not findings:
        return _empty_result(frame_id, frame_path, width, height, cell_count)
    return _recount(_empty_result(frame_id, frame_path, width, height, cell_count), findings)


def _recount(result: GridFrameAnalysisResult, cells: list[GridCellAnalysisResult]) -> GridFrameAnalysisResult:
    total = max(1, int(result.component_count or 0), len(cells))
    damage = _damage_score(cells, total) if cells else 0.0
    return replace(
        result,
        per_cell_results=tuple(cells),
        total_expected_cells=total,
        detected_cells=total,
        normal_cells=total - len(cells),
        suspicious_cells=0,
        broken_cells=len(cells),
        damage_score=float(damage),
        severity_level=GridDamageSeverityThresholds().level_for_score(damage),
    )


def conflict_features(cell: object) -> dict[str, float]:
    return {str(key): float(value) for key, value in (getattr(cell, "feature_snapshot", ()) or ())}


def filter_class_conflicts(
    result: GridFrameAnalysisResult | None,
    thresholds: ConflictThresholds,
    *,
    label: str = "",
) -> GridFrameAnalysisResult | None:
    """Keep the conflicts at or above the thresholds and recount the frame score.

    ``label`` names the other network on every kept conflict (shown in lists and tooltips).
    """

    if not isinstance(result, GridFrameAnalysisResult):
        return result
    limits = thresholds.normalized()
    kept: list[GridCellAnalysisResult] = []
    for cell in result.per_cell_results or ():
        features = conflict_features(cell)
        area = float(features.get(CONFLICT_AREA_FEATURE, 0.0))
        share = float(features.get(CONFLICT_SHARE_FEATURE, 0.0))
        if area < limits.min_area_px or share < limits.min_cell_share:
            continue
        kept.append(replace(cell, feature_cluster_label=label) if label else cell)
    if not label and len(kept) == len(result.per_cell_results or ()):
        return result
    return _recount(result, kept)


def cell_config_identity(config: CellErrorConfig | None) -> str:
    """Every setting of the cell check (sensitivities, debris floor, conductor zone, binarisation),
    for cache keys of pair results that depend on the verdict of a layer."""

    return repr(config or CellErrorConfig())


def _cache_key(
    path_a: Path,
    path_b: Path,
    frame_id: str,
    ones_bank: NormalBank | None = None,
    zeros_bank: NormalBank | None = None,
    config: CellErrorConfig | None = None,
) -> tuple[object, ...]:
    return (
        CONFLICT_ALGORITHM_VERSION,
        str(frame_id or ""),
        grid_anomaly._grid_cache_identity(path_a),
        grid_anomaly._grid_cache_identity(path_b),
        str(ones_bank.bank_id) if ones_bank is not None and ones_bank.ready else "",
        str(zeros_bank.bank_id) if zeros_bank is not None and zeros_bank.ready else "",
        cell_config_identity(config),
    )


def analyze_class_conflict_images(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    frame_id: str = "",
    frame_path: str = "",
    ones_path: Path | str | None = None,
    zeros_path: Path | str | None = None,
    ones_bank: NormalBank | None = None,
    zeros_bank: NormalBank | None = None,
    conductor_zone: bool = True,
    config: CellErrorConfig | None = None,
    use_cache: bool = True,
    ones_verdicts: LayerVerdicts | None = None,
    zeros_verdicts: LayerVerdicts | None = None,
) -> GridFrameAnalysisResult | None:
    """Find class conflicts from already-decoded grayscale masks (no second disk read)."""

    cfg = config if config is not None else CellErrorConfig(conductor_zone=bool(conductor_zone))
    first_path = Path(ones_path) if ones_path is not None else None
    second_path = Path(zeros_path) if zeros_path is not None else None
    cache_path = None
    if use_cache and first_path is not None and second_path is not None:
        cache_path = grid_anomaly._grid_damage_cache_path(
            _cache_key(first_path, second_path, frame_id, ones_bank, zeros_bank, cfg)
        )
        if cache_path.is_file():
            try:
                with cache_path.open("rb") as handle:
                    payload = pickle.load(handle)
                if isinstance(payload, GridFrameAnalysisResult):
                    return payload
            except Exception as error:
                _LOGGER.warning("Ignoring corrupt class-conflict cache entry %s: %s", cache_path, error)
    arr_a = np.asarray(image_a)
    arr_b = np.asarray(image_b)
    if arr_a.size == 0 or arr_b.size == 0:
        return None
    if arr_a.shape != arr_b.shape:
        arr_b = cv2.resize(arr_b, (arr_a.shape[1], arr_a.shape[0]), interpolation=cv2.INTER_NEAREST)
    label = frame_path or (
        f"{first_path.name}|{second_path.name}" if first_path is not None and second_path is not None else frame_id
    )
    result = analyze_class_conflict_masks(
        binarize_mask(arr_a, cfg.normalization),
        binarize_mask(arr_b, cfg.normalization),
        frame_id=frame_id,
        frame_path=label,
        ones_bank=ones_bank,
        zeros_bank=zeros_bank,
        config=cfg,
        ones_image=arr_a,
        zeros_image=arr_b,
        ones_verdicts=ones_verdicts,
        zeros_verdicts=zeros_verdicts,
    )
    if use_cache and cache_path is not None:
        try:
            grid_anomaly.GRID_DAMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            atomic_pickle_dump(cache_path, result)
        except (OSError, pickle.PickleError, TypeError, ValueError) as error:
            _LOGGER.warning("Could not store class-conflict cache for %s: %s", frame_id, error)
    return result


def analyze_class_conflict_frame_paths(
    ones_path: Path | str,
    zeros_path: Path | str,
    *,
    frame_id: str = "",
    ones_bank: NormalBank | None = None,
    zeros_bank: NormalBank | None = None,
    conductor_zone: bool = True,
    config: CellErrorConfig | None = None,
    use_cache: bool = True,
    ones_verdicts: LayerVerdicts | None = None,
    zeros_verdicts: LayerVerdicts | None = None,
) -> GridFrameAnalysisResult | None:
    """Load the two masks of a frame, binarise them like the cell analysis, and find conflicts."""

    first_path = Path(ones_path)
    second_path = Path(zeros_path)
    image_a = grid_anomaly._load_cv2_grayscale_image(first_path)
    image_b = grid_anomaly._load_cv2_grayscale_image(second_path)
    if image_a is None or image_b is None:
        return None
    return analyze_class_conflict_images(
        image_a,
        image_b,
        frame_id=frame_id,
        ones_path=first_path,
        zeros_path=second_path,
        ones_bank=ones_bank,
        zeros_bank=zeros_bank,
        conductor_zone=conductor_zone,
        config=config,
        use_cache=use_cache,
        ones_verdicts=ones_verdicts,
        zeros_verdicts=zeros_verdicts,
    )


def analyze_class_conflict_chunk(
    entries: tuple[tuple, ...],
    *,
    ones_bank: NormalBank | None = None,
    zeros_bank: NormalBank | None = None,
    conductor_zone: bool = True,
    config: CellErrorConfig | None = None,
    use_cache: bool = True,
) -> tuple[dict[str, dict[str, GridFrameAnalysisResult]], dict[str, str]]:
    """Conflicts of (frame key, ones mask path, zeros mask path) entries; an entry may carry the
    :class:`LayerVerdicts` of the ones and the zeros layer as two more items."""

    payloads: dict[str, dict[str, GridFrameAnalysisResult]] = {}
    errors: dict[str, str] = {}
    for entry in entries:
        key, ones_path, zeros_path = entry[:3]
        ones_verdicts, zeros_verdicts = entry[3:5] if len(entry) >= 5 else (None, None)
        try:
            result = analyze_class_conflict_frame_paths(
                ones_path,
                zeros_path,
                frame_id=key,
                ones_bank=ones_bank,
                zeros_bank=zeros_bank,
                conductor_zone=conductor_zone,
                config=config,
                use_cache=use_cache,
                ones_verdicts=ones_verdicts,
                zeros_verdicts=zeros_verdicts,
            )
        except Exception as error:
            errors[str(key)] = f"{type(error).__name__}: {error}"
            continue
        if result is None:
            errors[str(key)] = "decode_error"
            continue
        payloads[str(key)] = {PAIR_CONFLICT_LAYER: result}
    return payloads, errors
