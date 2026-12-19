"""detector: detect metalization explicit."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from contour._native import backend
from contour.utils import ensure_binary_mask
from contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal import (
    MetalDetectionResult,
    _requested_segmentation_strategy,
    _segmentation_config_from_recovery,
)
from contour.vision.metal_recovery.detector_parts.extract_polygons_per_instance import (
    _extract_polygons_cached,
    _extract_polygons_per_instance,
)
from contour.vision.metal_recovery.detector_parts.filter_conductors_by_source import (
    _filter_conductors_by_source_contrast,
)
from contour.vision.metal_recovery.detector_parts.filter_holes_by_source import _filter_holes_by_source_contrast
from contour.vision.metal_recovery.detector_parts.rasterize_accepted_conductors import _rasterize_accepted_conductors
from contour.vision.metal_recovery.pipeline_stages import (
    axis_gradient_debug_images,
    build_metal_segmentation_mask_staged,
)
from contour.vision.metal_recovery.strategy_registry import IMPLEMENTED_NEW_STRATEGIES

from ....application.preview_cancellation import raise_if_preview_cancelled


def _detect_metalization_explicit(
    image: np.ndarray,
    config: MetalRecoveryConfig,
    *,
    source_image: np.ndarray | None = None,
    mask_override: np.ndarray | None = None,
    include_axis_debug: bool = True,
    defer_debug: bool = False,
) -> MetalDetectionResult:
    """Detect conductors with one segmentation strategy.

    ``defer_debug=True`` keeps only ``metal_binary_mask`` and
    ``metal_filtered_mask`` in ``debug_images`` and stores the builder of the
    full dict in ``deferred_debug`` (see ``materialize_debug_images``).
    """
    gray = backend.metal_source_gray(image)
    if gray.size == 0:
        return MetalDetectionResult(params_snapshot=config.to_snapshot())

    if mask_override is None:
        segmentation = build_metal_segmentation_mask_staged(
            gray,
            _segmentation_config_from_recovery(config),
            include_debug=not defer_debug,
        )
        mask = ensure_binary_mask(segmentation.mask)
        pre_dbg = dict(segmentation.debug_images)
        pre_dbg_factory = segmentation.debug_factory
        instance_labels = segmentation.instance_labels
        strategy_timings = dict(segmentation.timings_ms)
        strategy_debug_data = dict(segmentation.debug_data)
    else:
        mask = ensure_binary_mask(mask_override)
        pre_dbg = {}
        pre_dbg_factory = None
        instance_labels = None
        strategy_timings = {}
        strategy_debug_data = {}
    raise_if_preview_cancelled()

    hole_source = source_image
    if hole_source is not None and hole_source.shape[:2] != gray.shape[:2]:
        hole_source = None
    from contour.vision.metal_recovery.structural_watershed import INSTANCE_IDENTITY_VARIANTS

    if (
        instance_labels is not None
        and (
            _requested_segmentation_strategy(config) in IMPLEMENTED_NEW_STRATEGIES
            or str(getattr(config, "structural_variant", "s2") or "s2") in INSTANCE_IDENTITY_VARIANTS
        )
        and backend.structural_positive_count(instance_labels) > 0
    ):
        polygons = _extract_polygons_per_instance(instance_labels, config)
    else:
        polygons = _extract_polygons_cached(mask, config)
    polygons = _filter_holes_by_source_contrast(
        polygons,
        hole_source,
        min_source_contrast=config.min_hole_source_contrast,
        min_source_contrast_fraction=config.min_hole_source_contrast_fraction,
    )
    polygons = _filter_conductors_by_source_contrast(
        polygons,
        hole_source,
        min_contrast=config.min_object_source_contrast,
        min_rim_contrast=config.min_object_rim_contrast,
        min_rim_area_fraction=config.min_object_rim_area_fraction,
    )

    accepted, border = backend.accept_metal(polygons, config, mask.shape[:2])
    accepted_mask = _rasterize_accepted_conductors(accepted, mask.shape[:2])

    def build_debug() -> dict[str, np.ndarray]:
        stage_dbg = pre_dbg_factory() if pre_dbg_factory is not None else pre_dbg
        dbg: dict[str, np.ndarray] = {
            "metal_source_gray": gray,
            "metal_binary_mask": mask,
            "metal_filtered_mask": accepted_mask,
            "metal_contour_extraction_mask": mask,
        }
        for key, value in stage_dbg.items():
            if isinstance(value, np.ndarray):
                dbg[key] = value
        if include_axis_debug:
            dbg.update(axis_gradient_debug_images(gray))
        dbg["metal_contours_raw"], dbg["metal_width_check"] = backend.metal_contour_debug(gray, mask, accepted_mask)
        return dbg

    if defer_debug:
        dbg: dict[str, np.ndarray] = {
            "metal_binary_mask": mask,
            "metal_filtered_mask": accepted_mask,
        }
    else:
        dbg = build_debug()

    params_snapshot = config.to_snapshot()
    if strategy_timings:
        params_snapshot["strategy_timings_ms"] = strategy_timings
    if strategy_debug_data:
        params_snapshot["strategy_debug_data"] = strategy_debug_data

    return MetalDetectionResult(
        accepted=accepted,
        rejected=[],
        suspicious=[],
        border=border,
        debug_images=dbg,
        params_snapshot=params_snapshot,
        deferred_debug=build_debug if defer_debug else None,
    )


if TYPE_CHECKING:
    from contour.vision.metal_recovery.detector_parts.metal_recovery_config import MetalRecoveryConfig
