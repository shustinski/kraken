"""Pixel-accurate geometry of dirty regions: closing, hole filtering, bridging and rasterization.

Qt-free helpers shared by dirt detection, overlay/view rendering, export and error linking.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - OpenCV is a hard dependency of the app
    cv2 = None

Contour = tuple[tuple[int, int], ...]


def region_contours(region) -> tuple[Contour, ...]:
    """All outer contours of a DirtRegion (falls back to single ``contour`` for v1 regions)."""

    contours = getattr(region, "contours", ()) or ()
    if contours:
        return tuple(contours)
    contour = getattr(region, "contour", ()) or ()
    return (contour,) if len(contour) >= 3 else ()


def region_holes(region) -> tuple[Contour, ...]:
    """All kept hole contours of a DirtRegion (empty for v1 regions)."""

    return tuple(getattr(region, "holes", ()) or ())


def close_dirty_mask(
    mask: np.ndarray,
    rx: int,
    ry: int,
    *,
    touch_borders: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> np.ndarray:
    """Morphological closing with an ellipse of radii (rx, ry).

    Borders that touch the frame edge are replicated before closing so regions reaching the edge
    are not eroded inward; interior crop borders are zero-padded so nothing leaks outside.
    """

    src = (mask > 0).astype(np.uint8)
    rx = max(0, int(rx))
    ry = max(0, int(ry))
    if (rx == 0 and ry == 0) or not src.any():
        return src > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))
    left_edge, top_edge, right_edge, bottom_edge = touch_borders
    h, w = src.shape
    padded = np.zeros((h + 2 * ry, w + 2 * rx), dtype=np.uint8)
    padded[ry : ry + h, rx : rx + w] = src
    if left_edge and rx > 0:
        padded[ry : ry + h, :rx] = src[:, :1]
    if right_edge and rx > 0:
        padded[ry : ry + h, rx + w :] = src[:, -1:]
    if top_edge and ry > 0:
        padded[:ry, rx : rx + w] = src[:1, :]
    if bottom_edge and ry > 0:
        padded[ry + h :, rx : rx + w] = src[-1:, :]
    if left_edge and top_edge and rx > 0 and ry > 0:
        padded[:ry, :rx] = src[0, 0]
    if right_edge and top_edge and rx > 0 and ry > 0:
        padded[:ry, rx + w :] = src[0, -1]
    if left_edge and bottom_edge and rx > 0 and ry > 0:
        padded[ry + h :, :rx] = src[-1, 0]
    if right_edge and bottom_edge and rx > 0 and ry > 0:
        padded[ry + h :, rx + w :] = src[-1, -1]
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
    return closed[ry : ry + h, rx : rx + w] > 0


def fill_small_holes(mask: np.ndarray, min_hole_area_px: float) -> np.ndarray:
    """Fill interior holes smaller than ``min_hole_area_px``; keep larger holes open."""

    out = (mask > 0).astype(np.uint8)
    if not out.any() or min_hole_area_px <= 0.0:
        return out > 0
    contours, hierarchy = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or not contours:
        return out > 0
    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        # In RETR_CCOMP, parent >= 0 means a hole inside an outer contour.
        if hier[idx][3] < 0:
            continue
        # Pixel area of a hole contour: contourArea + half perimeter approximates pixel count,
        # and matches the discrete interior well for both tiny and cell-sized holes.
        area = float(cv2.contourArea(cnt))
        if area < float(min_hole_area_px):
            cv2.drawContours(out, [cnt], -1, 1, thickness=-1)
    return out > 0


def extract_contours_and_holes(
    mask: np.ndarray,
    *,
    offset: tuple[int, int] = (0, 0),
    approx_eps: float = 1.0,
) -> tuple[tuple[Contour, ...], tuple[Contour, ...]]:
    """Extract outer contours (largest first) and hole contours in frame coordinates."""

    src = (mask > 0).astype(np.uint8)
    if not src.any():
        return (), ()
    contours, hierarchy = cv2.findContours(src, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or not contours:
        return (), ()
    ox, oy = int(offset[0]), int(offset[1])
    hier = hierarchy[0]
    outers: list[tuple[float, Contour]] = []
    holes: list[tuple[float, Contour]] = []
    for idx, cnt in enumerate(contours):
        area = float(cv2.contourArea(cnt))
        poly = cv2.approxPolyDP(cnt, float(approx_eps), True) if approx_eps > 0 else cnt
        pts = poly.reshape(-1, 2)
        if len(pts) < 3:
            pts = cnt.reshape(-1, 2)
        if len(pts) < 3:
            continue
        ring: Contour = tuple((int(x) + ox, int(y) + oy) for x, y in pts)
        if hier[idx][3] < 0:
            outers.append((area, ring))
        else:
            holes.append((area, ring))
    outers.sort(key=lambda item: -item[0])
    holes.sort(key=lambda item: -item[0])
    return tuple(ring for _, ring in outers), tuple(ring for _, ring in holes)


def _sample_contour_points(mask_u8: np.ndarray, max_points: int = 160) -> np.ndarray:
    """Boundary points of a component for fast pairwise distance queries."""

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.vstack([c.reshape(-1, 2) for c in contours])
    if len(pts) > max_points:
        step = max(1, len(pts) // max_points)
        pts = pts[::step]
    return pts.astype(np.float32)


def _bbox_gap_cells(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    pitch_x: float,
    pitch_y: float,
) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    dx = max(0, bx - (ax + aw), ax - (bx + bw))
    dy = max(0, by - (ay + ah), ay - (by + bh))
    return float(np.hypot(dx / pitch_x, dy / pitch_y))


def group_and_bridge_components(
    closed_mask: np.ndarray,
    *,
    pitch_x: float,
    pitch_y: float,
    merge_gap_cells: float,
) -> list[tuple[np.ndarray, int, list[np.ndarray]]]:
    """Group connected components whose gap is <= ``merge_gap_cells`` cell pitches and bridge them.

    Returns a list of ``(group_mask_bool, part_count, member_masks_bool)``.
    """

    src = (closed_mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(src, connectivity=8)
    if count <= 1:
        return []
    n = count - 1
    if n == 1 or merge_gap_cells <= 0.0:
        return [((labels == i), 1, [labels == i]) for i in range(1, count)]

    boxes = [
        (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]), int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        for i in range(1, count)
    ]
    pts_cache: dict[int, np.ndarray] = {}

    def get_pts(idx: int) -> np.ndarray:
        pts = pts_cache.get(idx)
        if pts is None:
            bx, by, bw, bh = boxes[idx]
            sub = (labels[by : by + bh, bx : bx + bw] == (idx + 1)).astype(np.uint8)
            pts = _sample_contour_points(sub)
            if len(pts):
                pts = pts + np.array([bx, by], dtype=np.float32)
            pts_cache[idx] = pts
        return pts

    gap_limit = float(merge_gap_cells)
    inv_px = 1.0 / float(pitch_x)
    inv_py = 1.0 / float(pitch_y)
    # Collect candidate edges where exact boundary distance <= merge_gap_cells.
    edges: list[tuple[float, int, int, tuple[int, int], tuple[int, int]]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if _bbox_gap_cells(boxes[i], boxes[j], pitch_x, pitch_y) > gap_limit:
                continue
            pa = get_pts(i)
            pb = get_pts(j)
            if not len(pa) or not len(pb):
                continue
            dx = (pa[:, 0:1] - pb[None, :, 0]) * inv_px
            dy = (pa[:, 1:2] - pb[None, :, 1]) * inv_py
            dist2 = dx * dx + dy * dy
            flat = int(np.argmin(dist2))
            min_dist = float(np.sqrt(dist2.ravel()[flat]))
            if min_dist <= gap_limit:
                ia, ib = divmod(flat, len(pb))
                p1 = (int(round(float(pa[ia, 0]))), int(round(float(pa[ia, 1]))))
                p2 = (int(round(float(pb[ib, 0]))), int(round(float(pb[ib, 1]))))
                edges.append((min_dist, i, j, p1, p2))

    # Kruskal MST within each connected cluster of close components.
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    mst_edges_by_root: dict[int, list[tuple[tuple[int, int], tuple[int, int]]]] = {}
    mst_edges: list[tuple[int, int, tuple[int, int], tuple[int, int]]] = []
    for _dist, i, j, p1, p2 in sorted(edges, key=lambda e: e[0]):
        ra, rb = find(i), find(j)
        if ra == rb:
            continue
        parent[ra] = rb
        mst_edges.append((i, j, p1, p2))

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    for i, _j, p1, p2 in mst_edges:
        mst_edges_by_root.setdefault(find(i), []).append((p1, p2))

    bridge_thickness = max(3, int(round(0.20 * min(pitch_x, pitch_y))))
    out: list[tuple[np.ndarray, int, list[np.ndarray]]] = []
    for root, members in clusters.items():
        member_masks = [labels == (m + 1) for m in members]
        group_u8 = np.zeros(src.shape, dtype=np.uint8)
        for m_mask in member_masks:
            group_u8[m_mask] = 1
        for p1, p2 in mst_edges_by_root.get(root, ()):
            cv2.line(group_u8, p1, p2, 1, thickness=bridge_thickness)
        out.append((group_u8 > 0, len(members), member_masks))
    return out


def rasterize_region_mask(
    region,
    *,
    roi: tuple[int, int, int, int] | None = None,
    width: int = 0,
    height: int = 0,
) -> np.ndarray:
    """Boolean mask of a region (outer contours filled, holes cut out).

    When ``roi = (x0, y0, w, h)`` is given, rasterizes only that window (much faster for
    small cell/region intersection checks).
    """

    if roi is not None:
        ox, oy, rw, rh = (int(v) for v in roi)
    else:
        ox, oy, rw, rh = 0, 0, max(1, int(width)), max(1, int(height))
    mask = np.zeros((max(1, rh), max(1, rw)), dtype=np.uint8)
    outers = region_contours(region)
    if not outers:
        return mask > 0
    for ring in outers:
        if len(ring) >= 3:
            pts = np.asarray(ring, dtype=np.int32)
            if ox or oy:
                pts = pts - np.array([ox, oy], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 1)
    for hole in region_holes(region):
        if len(hole) >= 3:
            pts = np.asarray(hole, dtype=np.int32)
            if ox or oy:
                pts = pts - np.array([ox, oy], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 0)
    return mask > 0


def fill_regions_label_image(regions: Sequence, width: int, height: int) -> np.ndarray:
    """Frame-sized label image: each pixel holds its region id (0 outside or inside a hole)."""

    h = max(1, int(height))
    w = max(1, int(width))
    dtype = np.uint8 if len(regions) <= 255 else np.uint16
    label = np.zeros((h, w), dtype=dtype)
    # Larger ids first so a smaller id wins where outlines touch; rasterize per region bbox
    # so a hole in one region never erases another region sitting inside that hole.
    for region in sorted(regions, key=lambda item: -item.id):
        if not region_contours(region):
            continue
        bx, by, bw, bh = (int(v) for v in region.bbox)
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(w, bx + bw), min(h, by + bh)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = rasterize_region_mask(region, roi=(x0, y0, x1 - x0, y1 - y0))
        label[y0:y1, x0:x1][mask] = int(region.id)
    return label
