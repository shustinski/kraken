"""marker_consolidation: render debug."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from contour.utils import ensure_uint8


def _connected_with_stats(
    mask: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    from contour._native.backend import structural_connected

    return structural_connected(mask)


def _positive_id_count(labels: np.ndarray) -> int:
    from contour._native.backend import structural_positive_count

    return structural_positive_count(labels)


def _compact_labels(labels: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_compact

    return structural_compact(labels)


def _empty_band_images(shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    empty = np.zeros((*shape, 3), dtype=np.uint8)
    return {
        "metal_structural_conductor_bands": empty,
        "metal_structural_transverse_samples": empty,
        "metal_structural_band_groups_accepted": empty,
        "metal_structural_band_groups_rejected": empty,
    }


def _find(parent: np.ndarray, item: int) -> int:
    from contour._native.backend import structural_find

    return structural_find(parent, item)


def _union(parent: np.ndarray, left: int, right: int) -> None:
    from contour._native.backend import structural_union

    structural_union(parent, left, right)


def _remap_by_parent(labels: np.ndarray, parent: np.ndarray) -> np.ndarray:
    from contour._native.backend import structural_remap

    return structural_remap(labels, parent)


def _acute_angle_delta(first: float, second: float) -> float:
    from contour._native.backend import structural_acute_angle

    return structural_acute_angle(first, second)


def _label_overlay(labels: np.ndarray) -> np.ndarray:
    color = np.zeros((*labels.shape, 3), dtype=np.uint8)
    positive = labels > 0
    if not np.any(positive):
        return color
    hsv = np.zeros((*labels.shape, 3), dtype=np.uint8)
    hsv[:, :, 0] = ((labels.astype(np.int32) * 37) % 180).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.where(positive, 220, 0).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _draw_links(
    base: np.ndarray,
    links: tuple[RidgeLink, ...],
    color: tuple[int, int, int],
    *,
    reason: str | None = None,
) -> np.ndarray:
    canvas = cv2.cvtColor(ensure_uint8(base), cv2.COLOR_GRAY2BGR)
    canvas = (canvas.astype(np.float32) * 0.55).astype(np.uint8)
    for link in links:
        if reason is not None and link.reason != reason:
            continue
        cv2.line(canvas, link.point_a, link.point_b, color, 1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, link.point_a, 1, color, -1)
        cv2.circle(canvas, link.point_b, 1, color, -1)
    return canvas


def _render_debug(
    intensity: np.ndarray,
    *,
    ridge_raw: np.ndarray,
    ridge_logical: np.ndarray,
    wide_raw: np.ndarray,
    wide_logical: np.ndarray,
    combined: np.ndarray,
    accepted: tuple[RidgeLink, ...],
    rejected: tuple[RidgeLink, ...],
) -> dict[str, np.ndarray]:
    return {
        "metal_structural_ridge_fragments": _label_overlay(ridge_raw),
        "metal_structural_wide_fragments": _label_overlay(wide_raw),
        "metal_structural_ridge_links_accepted": _draw_links(intensity, accepted, (0, 220, 0)),
        "metal_structural_ridge_links_rejected": _draw_links(intensity, rejected, (0, 200, 255)),
        "metal_structural_ridge_links_boundary_veto": _draw_links(
            intensity,
            rejected,
            (0, 0, 255),
            reason="boundary_veto",
        ),
        "metal_structural_logical_ridge": _label_overlay(ridge_logical),
        "metal_structural_logical_wide": _label_overlay(wide_logical),
        "metal_structural_logical_markers": _label_overlay(combined),
    }


if TYPE_CHECKING:
    from contour.vision.metal_recovery.marker_consolidation_parts.ridge_link import RidgeLink
