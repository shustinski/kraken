"""Pure threshold fitting for heuristic contact-recognition feedback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ...vision.via_detection import ViaDetection
from ..processing import ContourExtractionSettings


@dataclass(frozen=True, slots=True)
class ContactFeedbackChange:
    field: str
    feature: str
    old_value: float
    new_value: float


@dataclass(frozen=True, slots=True)
class ContactFeedbackAdjustment:
    changes: tuple[ContactFeedbackChange, ...] = ()
    selected_feature: str | None = None
    reason: str = ""
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _ThresholdSpec:
    field: str
    feature: str
    direction: Literal["min", "max"]
    domain_min: float
    domain_max: float
    step: float


# The order is also the deterministic tie-break priority for negative feedback.
_BASE_SPECS = (
    _ThresholdSpec("heuristic_min_circularity", "circularity", "min", 0.0, 1.0, 0.001),
    _ThresholdSpec("heuristic_min_compactness", "compactness", "min", 0.0, 1.0, 0.001),
    _ThresholdSpec("heuristic_min_center_contrast", "contrast", "min", 0.0, 255.0, 0.1),
    _ThresholdSpec("heuristic_min_peak_prominence", "prominence", "min", 0.0, 255.0, 0.1),
    _ThresholdSpec("heuristic_min_edge_sharpness", "edge_sharpness", "min", 0.0, 10.0, 0.01),
    _ThresholdSpec("heuristic_max_elongation", "aspect", "max", 1.0, 20.0, 0.01),
    _ThresholdSpec("heuristic_max_line_coherence", "line_coherence", "max", 0.0, 1.0, 0.01),
    _ThresholdSpec("heuristic_min_center_brightness", "center_brightness", "min", 0.0, 255.0, 0.1),
    _ThresholdSpec("heuristic_max_center_drift_ratio", "center_drift_ratio", "max", 0.1, 1.5, 0.01),
)


def _feature_value(detection: ViaDetection, feature: str) -> float:
    from contour._native.backend import via_feedback_feature

    return via_feedback_feature(detection, feature)


def _quantize_outward(value: float, step: float, direction: Literal["min", "max"]) -> float:
    from contour._native.backend import via_feedback_quantize

    return via_feedback_quantize(value, step, direction)


def fit_positive_contact(
    settings: ContourExtractionSettings,
    detection: ViaDetection | None,
) -> ContactFeedbackAdjustment:
    from contour._native.backend import via_feedback_positive

    return via_feedback_positive(settings, detection, _BASE_SPECS)


def fit_negative_contact(
    settings: ContourExtractionSettings,
    removed: ViaDetection | None,
    references: list[ViaDetection],
) -> ContactFeedbackAdjustment:
    from contour._native.backend import via_feedback_negative

    return via_feedback_negative(settings, removed, references, _BASE_SPECS)
