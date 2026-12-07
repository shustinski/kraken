"""Link cell-check errors to dirty regions (post-hoc, from finished results only).

Qt-free. Never mutates error classes or scores; computes dirt-zone tags on demand and
supports hiding errors inside dirt zones without rerunning cell analysis.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - OpenCV is a hard dependency of the app
    cv2 = None

from .dirt_geometry import rasterize_region_mask, region_contours
from .dirt_regions import LEVELS, DirtRegion, FrameDirtResult
from .grid_anomaly import LEFTOVER_DEBRIS_FEATURE, GridFrameAnalysisResult
from .grid_narrowing import _cell_like, with_cells

_LEVEL_RANK = {level: idx for idx, level in enumerate(LEVELS)}
_PAIR_ONLY_REASONS = frozenset({"class_conflict", "network_only"})

# One-refresh cache shared by filter_frame_result_by_dirt and the error list.
# Keyed by (id(cell), id(regions)); values keep strong refs so freed tuples cannot reuse an id
# and a colliding key is rejected by ``is`` checks before the cached level is returned.
_cell_dirt_level_cache: dict[tuple[int, int], tuple[object, object, str]] | None = None


def begin_cell_dirt_level_cache() -> None:
    """Start a short-lived cache for one UI refresh (hide-in-dirt toggle)."""

    global _cell_dirt_level_cache
    _cell_dirt_level_cache = {}


def end_cell_dirt_level_cache() -> None:
    """Drop the one-refresh cache (releases retained cell/regions refs)."""

    global _cell_dirt_level_cache
    _cell_dirt_level_cache = None


def combine_dirt_regions(*results: FrameDirtResult | None) -> tuple[DirtRegion, ...]:
    """Union of dirty regions from one layer (single-layer view) or two layers (pair view)."""

    combined: list[DirtRegion] = []
    for result in results:
        if result is None:
            continue
        regions = getattr(result, "regions", ()) or ()
        if regions:
            combined.extend(regions)
    return tuple(combined)


def _cell_bbox(cell) -> tuple[int, int, int, int] | None:
    bbox = getattr(cell, "bbox", None)
    if bbox is None or len(bbox) < 4:
        return None
    bx, by, bw, bh = (int(v) for v in bbox[:4])
    if bw <= 0 or bh <= 0:
        return None
    return bx, by, bw, bh


def _cell_outline_points(cell) -> np.ndarray | None:
    outline = getattr(cell, "outline", None)
    if outline is None:
        return None
    if isinstance(outline, np.ndarray):
        pts = outline.reshape(-1, 2)
        return pts.astype(np.int32) if len(pts) >= 3 else None
    try:
        if len(outline) < 3:
            return None
        pts = np.asarray(outline, dtype=np.int32).reshape(-1, 2)
        return pts if len(pts) >= 3 else None
    except Exception:
        return None


def _cell_intersects_region(
    bx: int,
    by: int,
    bw: int,
    bh: int,
    outline_pts: np.ndarray | None,
    region: DirtRegion,
) -> bool:
    rx, ry, rw, rh = (int(v) for v in region.bbox[:4])
    ix0 = max(bx, rx)
    iy0 = max(by, ry)
    ix1 = min(bx + bw, rx + rw)
    iy1 = min(by + bh, ry + rh)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    if cv2 is None or not region_contours(region):
        return True
    iw = ix1 - ix0
    ih = iy1 - iy0
    region_mask = rasterize_region_mask(region, roi=(ix0, iy0, iw, ih))
    if not region_mask.any():
        return False
    if outline_pts is None:
        # No outline: bbox covers the entire intersection window [ix0:ix1, iy0:iy1].
        return True
    cell_mask = np.zeros((ih, iw), dtype=np.uint8)
    shifted = outline_pts - np.array([ix0, iy0], dtype=np.int32)
    cv2.fillPoly(cell_mask, [shifted], 1)
    return bool((region_mask & (cell_mask > 0)).any())


def cell_dirt_level(cell, regions: Sequence[DirtRegion]) -> str:
    """Strongest dirt level of any region intersecting ``cell`` (empty string if none).

    Intersection checks any shared pixel between ``cell.outline`` (or ``cell.bbox`` when no
    outline is present) and the region mask with holes excluded.
    """

    if not regions:
        return ""
    cache = _cell_dirt_level_cache
    cache_key: tuple[int, int] | None = None
    if cache is not None:
        # Fast path: numeric ids; confirm identity so a recycled id cannot return a stale level.
        cache_key = (id(cell), id(regions))
        cached = cache.get(cache_key)
        if cached is not None:
            cached_cell, cached_regions, cached_level = cached
            if cached_cell is cell and cached_regions is regions:
                return cached_level
    bbox = _cell_bbox(cell)
    if bbox is None:
        if cache is not None and cache_key is not None:
            cache[cache_key] = (cell, regions, "")
        return ""
    bx, by, bw, bh = bbox
    outline_pts: np.ndarray | None = None
    outline_loaded = False
    best_level = ""
    best_rank = -1
    for region in regions:
        level = str(getattr(region, "level", "") or "")
        rank = _LEVEL_RANK.get(level, -1)
        if rank <= best_rank:
            continue
        rx, ry, rw, rh = (int(v) for v in region.bbox[:4])
        if bx + bw <= rx or rx + rw <= bx or by + bh <= ry or ry + rh <= by:
            continue
        if not outline_loaded:
            outline_pts = _cell_outline_points(cell)
            outline_loaded = True
        if _cell_intersects_region(bx, by, bw, bh, outline_pts, region):
            best_level = level
            best_rank = rank
            if best_rank == len(LEVELS) - 1:
                break
    if cache is not None and cache_key is not None:
        cache[cache_key] = (cell, regions, best_level)
    return best_level


def frame_cell_dirt_levels(
    result: GridFrameAnalysisResult | None,
    regions: Sequence[DirtRegion],
) -> dict[int, str]:
    """Map ``cell_index -> dirt_level`` for non-normal cells of ``result`` overlapping ``regions``."""

    if result is None or not regions:
        return {}
    levels: dict[int, str] = {}
    cells = getattr(result, "per_cell_results", getattr(result, "cells", ())) or ()
    for index, cell in enumerate(cells):
        status = str(getattr(cell, "status", "") or "")
        if status == "normal":
            continue
        reasons = tuple(str(r) for r in (getattr(cell, "reasons", ()) or ()))
        if reasons == ("conductor_zone",):
            continue
        level = cell_dirt_level(cell, regions)
        if level:
            levels[index] = level
    return levels


def filter_frame_result_by_dirt(
    result: GridFrameAnalysisResult | None,
    regions: Sequence[DirtRegion],
    *,
    hide_in_dirt: bool,
) -> GridFrameAnalysisResult | None:
    """Hide errors that overlap any dirty region and recount the frame score/counters.

    Returns the exact same object when nothing changes.
    """

    if not hide_in_dirt or not isinstance(result, GridFrameAnalysisResult) or not regions:
        return result
    changed = False
    kept_cells = []
    for cell in result.per_cell_results or ():
        status = str(getattr(cell, "status", "") or "")
        reasons = tuple(str(r) for r in (getattr(cell, "reasons", ()) or ()))
        if status == "normal" or not reasons or reasons == ("conductor_zone",):
            kept_cells.append(cell)
            continue
        if not cell_dirt_level(cell, regions):
            kept_cells.append(cell)
            continue
        changed = True
        # Pair-only findings and leftover debris are removed; cell-sized defects revert to normal.
        if _PAIR_ONLY_REASONS.intersection(reasons):
            continue
        features = dict(getattr(cell, "feature_snapshot", None) or ())
        if LEFTOVER_DEBRIS_FEATURE in features or not _cell_like(features):
            continue
        kept_cells.append(replace(cell, reasons=(), status="normal", score=0.0))
    if not changed:
        return result
    return with_cells(result, kept_cells)
