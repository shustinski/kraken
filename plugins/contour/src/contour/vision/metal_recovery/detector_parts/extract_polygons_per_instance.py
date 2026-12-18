"""detector: extract polygons per instance."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend as _native
from contour.contour_extractor import extract_polygons
from contour.domain import PolygonData
from contour.utils import ensure_uint8
from contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal import (
    _contour_config_signature,
    _ContourStageCache,
    contour_extraction_settings_from_metal,
)
from contour.vision.metal_recovery.detector_parts.module_state import (
    _CONTOUR_CACHE,
    _CONTOUR_CACHE_MAX_ITEMS,
)
from contour.vision.metal_recovery.pipeline_stages import image_signature


def _extract_polygons_per_instance(
    labels: np.ndarray,
    config: MetalRecoveryConfig,
) -> list[PolygonData]:
    return _native.vector_extract_instances(labels, contour_extraction_settings_from_metal(config))


def _extract_polygons_cached(mask: np.ndarray, config: MetalRecoveryConfig) -> list[PolygonData]:
    mask_sig = image_signature(ensure_uint8(mask))
    cfg_sig = _contour_config_signature(config)
    cached = _CONTOUR_CACHE.get(mask_sig)
    if cached is not None and cached.mask_sig == mask_sig and cached.config_sig == cfg_sig:
        return [polygon.clone() for polygon in cached.polygons]

    extraction_settings = contour_extraction_settings_from_metal(config)
    polygons = extract_polygons(mask, extraction_settings)
    while len(_CONTOUR_CACHE) >= _CONTOUR_CACHE_MAX_ITEMS:
        oldest = next(iter(_CONTOUR_CACHE))
        _CONTOUR_CACHE.pop(oldest, None)
    _CONTOUR_CACHE[mask_sig] = _ContourStageCache(
        mask_sig=mask_sig,
        config_sig=cfg_sig,
        polygons=[polygon.clone() for polygon in polygons],
    )
    return polygons


if TYPE_CHECKING:
    from contour.vision.metal_recovery.detector_parts.metal_recovery_config import MetalRecoveryConfig
