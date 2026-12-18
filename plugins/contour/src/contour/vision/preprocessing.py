"""Preprocessing presets for SEM: illumination flattening, mild denoising, CLAHE."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import cv2
import numpy as np

from .._native import backend
from . import io_normalize
from .schemas import SemPolarity

try:
    from ..utils import ensure_uint8
except ImportError:  # pragma: no cover

    def ensure_uint8(image: Any) -> np.ndarray:  # type: ignore[misc]
        return io_normalize.ensure_uint8_local(image)


class NoiseLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """SEM preprocessing parameters shared by presets and typed UI settings."""

    clahe_clip: float = 2.0
    clahe_grid: int = 8
    subtract_background: bool = True
    background_sigma_fraction: float = 0.04
    denoise: NoiseLevel = NoiseLevel.MEDIUM


def metal_preprocess_config_from_settings(settings: Any) -> PreprocessConfig:
    """Build the conductor-recognition preprocessing used by the real benchmark."""

    raw_noise = str(getattr(settings, "metal_preprocess_denoise", "low") or "low")
    noise = NoiseLevel(raw_noise) if raw_noise in {level.value for level in NoiseLevel} else NoiseLevel.LOW
    return PreprocessConfig(
        clahe_clip=max(0.1, min(20.0, float(getattr(settings, "metal_preprocess_clahe_clip", 2.0) or 2.0))),
        clahe_grid=max(2, min(64, int(getattr(settings, "metal_preprocess_clahe_grid", 8) or 8))),
        subtract_background=bool(getattr(settings, "metal_preprocess_subtract_background", True)),
        background_sigma_fraction=max(
            0.005,
            min(
                0.25,
                float(getattr(settings, "metal_preprocess_background_sigma_fraction", 0.05) or 0.05),
            ),
        ),
        denoise=noise,
    )


def _auto_odd_kernel(gray: np.ndarray, sigma_fraction: float) -> int:
    side = round(min(gray.shape[0], gray.shape[1]) * float(sigma_fraction))
    side = max(15, min(side, 201))
    if side % 2 == 0:
        side += 1
    return side


def flatten_illumination(gray: np.ndarray, sigma_fraction: float) -> np.ndarray:
    return backend.sem_flatten(ensure_uint8(gray), sigma_fraction)


def apply_clahe(gray: np.ndarray, *, clip: float, grid: int) -> np.ndarray:
    g = ensure_uint8(gray)
    tile = max(2, int(grid))
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(tile, tile))
    return clahe.apply(g)


def denoise(gray: np.ndarray, level: NoiseLevel) -> np.ndarray:
    return backend.sem_denoise(ensure_uint8(gray), level)


def preprocess_for_sem(gray: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    return backend.sem_preprocess(ensure_uint8(gray), config)


def guess_polarity(gray: np.ndarray) -> SemPolarity:
    """Heuristic: compare tails of the histogram; SEM conductors often differ by dataset."""

    return SemPolarity.DARK_FOREGROUND if backend.sem_dark(ensure_uint8(gray)) else SemPolarity.BRIGHT_FOREGROUND
