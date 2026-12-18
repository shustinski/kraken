"""
Filled-region segmentation for SEM (not edge-only): outputs a *paint-style* uint8 mask.

Design goals:
- avoid single global Otsu as the only path;
- use adaptive *local* thresholds on illumination-flattened data;
- auto-select or blend strategies using a cheap quality score;
- use conservative morphology (small close for connectivity; avoid big openings that
  swallow holes — interior voids are preserved via ``RETR_TREE`` on the mask).

*Assumption:* foreground objects are either darker or brighter than the background
in a *locally* consistent way after preprocessing (``guess_polarity`` in preprocessing).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from contour._native import backend

from ..preprocessing import PreprocessConfig, guess_polarity, preprocess_for_sem
from ..schemas import SemPolarity

try:
    from ...utils import ensure_uint8
except ImportError:  # pragma: no cover
    from ..io_normalize import ensure_uint8_local as ensure_uint8


class SegmentationStrategyName(StrEnum):
    ADAPTIVE_MEAN = "adaptive_mean"
    ADAPTIVE_GAUSS = "adaptive_gauss"
    SAUVOLA = "sauvola_like"
    CEDGE_FILL = "cedge_fill"


@dataclass(frozen=True, slots=True)
class FilledMaskSegmentationConfig:
    """Internal tuning; user selects only :class:`SegPreset` in UI."""

    block_size: int = 35
    c_adaptive: int = 7
    sauvola_window: int = 31
    sauvola_k: float = 0.12
    close_radius: int = 2
    min_component_area: int = 20
    max_hole_fill_area: int = 200  # only tiny speckles, not true interior holes


@dataclass(frozen=True, slots=True)
class SegPreset:
    id: str
    noise: str  # "low" | "medium" | "high" — maps to :class:`preprocessing.NoiseLevel`


@dataclass(slots=True)
class FilledMaskResult:
    mask: np.ndarray
    strategy: str
    alternatives: list[tuple[str, float]]
    preprocessed: np.ndarray
    polarity: SemPolarity


def _odd(n: int) -> int:
    m = int(n)
    if m % 2 == 0:
        m += 1
    return max(3, m)


def _sauvola_bin(gray: np.ndarray, window: int, k: float, dark_foreground: bool) -> np.ndarray:
    """Local Sauvola (OpenCV box blur); R fixed at half dynamic range in float [0,1]."""

    return backend.sem_sauvola(gray, window, k, dark_foreground)


def _adaptive(gray: np.ndarray, method: int, block: int, c: int, invert: bool) -> np.ndarray:
    b = _odd(block)
    raw = cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, b, c)
    if invert:
        raw = cv2.bitwise_not(raw)
    return raw


def _canny_closed_fill(gray: np.ndarray, dark_fg: bool) -> np.ndarray:
    """Fallback: strong-gradient ridge → closed boundary → fill *outside*; interior becomes FG."""

    return backend.sem_canny(gray, dark_fg)


def _morphology_conservative(mask: np.ndarray, close_radius: int, max_hole_area: int) -> np.ndarray:
    return backend.repair_mask(ensure_uint8(mask), close_radius, max_hole_area, 0)


def _fill_small_holes(mask: np.ndarray, *, max_area: int) -> np.ndarray:
    return backend.repair_mask(mask, 0, max_area, 0)


def _quality_score(gray: np.ndarray, mask: np.ndarray) -> float:
    """Heuristic: boundary gradient energy + local contrast inside mask (higher = sharper)."""

    return backend.sem_score(gray, ensure_uint8(mask))


def _filter_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    return backend.component_area(ensure_uint8(mask), min_area, 0)


def extract_filled_mask(
    gray: np.ndarray,
    *,
    config: FilledMaskSegmentationConfig,
    preprocess: PreprocessConfig,
    polarity: SemPolarity | None = None,
) -> FilledMaskResult:
    g0 = ensure_uint8(gray)
    prep = preprocess_for_sem(g0, preprocess)
    pol = polarity or guess_polarity(prep)
    if pol == SemPolarity.AUTO:
        pol = guess_polarity(prep)
    dark_fg = pol is SemPolarity.DARK_FOREGROUND
    best_mask, scores = backend.sem_masks(prep, config, dark_fg)
    alternatives: list[tuple[str, float]] = [(SegmentationStrategyName(name), score) for name, score in scores]
    best_name = alternatives[0][0]

    return FilledMaskResult(
        mask=best_mask,
        strategy=best_name,
        alternatives=alternatives,
        preprocessed=prep,
        polarity=pol,
    )


def label_segmentation_strategies() -> list[str]:
    return [m.value for m in SegmentationStrategyName]
