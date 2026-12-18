"""Template-based via detection: multi-template matchTemplate + NMS (not the main default)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import TemplateViaDetectorConfig
from .result import DetectionResult, ViaDetection

_MAX_BELOW_THRESHOLD_PER_TEMPLATE_SCALE = 2_000
_MAX_BELOW_THRESHOLD_RESULTS = 10_000


@dataclass(frozen=True, slots=True)
class TemplateRawMatch:
    x: float
    y: float
    bbox: tuple[int, int, int, int]
    score: float
    diameter_estimate: float
    template_index: int = 0


def detect_vias_template(image: np.ndarray, config: TemplateViaDetectorConfig) -> DetectionResult:
    raw, shape = detect_vias_template_raw(image, config)
    return score_vias_template_raw(raw, shape, config)


def detect_vias_template_raw(
    image: np.ndarray, config: TemplateViaDetectorConfig
) -> tuple[list[TemplateRawMatch], tuple[int, int]]:
    from contour._native.backend import via_template_raw

    rows, shape = via_template_raw(image, config)
    return [
        TemplateRawMatch(x, y, (left, top, width, height), score, diameter, index)
        for x, y, left, top, width, height, score, diameter, index in rows
    ], shape


def score_vias_template_raw(
    raw_matches: list[TemplateRawMatch], image_shape: tuple[int, int], config: TemplateViaDetectorConfig
) -> DetectionResult:
    h, w = image_shape
    base = dict(config.snapshot())
    from contour._native.backend import via_score_template

    acc, below, below_threshold_count = via_score_template(raw_matches, config)

    dbg = {
        "source_gray": np.zeros((h, w, 3), np.uint8),
        "template_count": np.zeros((h, w, 3), np.uint8),
    }
    return DetectionResult(
        method="template",
        accepted=acc,
        rejected=[],
        below_threshold=below,
        debug_images=dbg,
        parameters_snapshot={
            **base,
            "raw_matches": len(raw_matches),
            "below_threshold_count": below_threshold_count,
            "below_threshold_debug_count": len(below),
        },
    )


def _template_threshold(config: TemplateViaDetectorConfig, template_index: int) -> float:
    value = (
        config.min_correlations[template_index]
        if template_index < len(config.min_correlations)
        else config.min_correlation
    )
    return max(0.0, min(1.0, float(value))) * 100.0


def _raw_match_detection(
    raw: TemplateRawMatch,
    config: TemplateViaDetectorConfig,
) -> ViaDetection:
    return ViaDetection(
        raw.x,
        raw.y,
        raw.bbox,
        raw.score,
        float(config.output_diameters[raw.template_index])
        if raw.template_index < len(config.output_diameters)
        else raw.diameter_estimate,
        raw.score * 0.32,
        raw.score * 0.20,
        0.5,
        float(max(raw.bbox[2], raw.bbox[3]) / (min(raw.bbox[2], raw.bbox[3]) + 1e-6)),
        "template",
        None,
        raw.template_index,
    )


def _suppress_duplicate_matches(
    eligible: list[tuple[TemplateRawMatch, ViaDetection]],
) -> list[tuple[TemplateRawMatch, ViaDetection]]:
    """Apply the original variable-radius NMS using a uniform spatial grid."""
    from contour._native.backend import via_template_nms

    indices = via_template_nms([(detection.x, detection.y, raw.bbox[2], raw.bbox[3]) for raw, detection in eligible])
    return [eligible[index] for index in indices]


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.shape[2] >= 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image[:, :, 0].astype(np.uint8, copy=False)


def _iter_scales(smin: float, smax: float, step: float) -> list[float]:
    if smax < smin:
        smin, smax = smax, smin
    if step <= 0:
        return [1.0]
    out: list[float] = []
    x = smin
    while x <= smax + 1e-6:
        out.append(float(round(x, 4)))
        x += step
    return out or [1.0]


def _collect_peaks(
    res: np.ndarray,
    tmpl: np.ndarray,
    thr: float,
    out: list[TemplateRawMatch],
    *,
    template_index: int,
    below_threshold_limit: int = 0,
) -> None:
    from contour._native.backend import via_template_peaks

    th, tw = tmpl.shape[:2]
    for x, y, left, top, width, height, score, diameter, index in via_template_peaks(
        res, int(th), int(tw), float(thr), int(template_index), int(below_threshold_limit)
    ):
        out.append(TemplateRawMatch(x, y, (left, top, width, height), score, diameter, index))
