"""Incremental conductor segmentation: contrast/Otsu → morphology → mask."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields, replace
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from contour._native import backend

from ...application.preview_cancellation import raise_if_preview_cancelled
from ...utils import ensure_binary_mask, ensure_uint8
from ..schemas import SemPolarity
from .gradient_watershed import (
    GradientWatershedConfig,
    gradient_watershed_config_from_object,
)
from .seeded_segmentation import seeded_segmentation_mask
from .segmentation import (
    MetalSegmentationConfig,
    MetalSegmentationResult,
    apply_topology_repair,
    filter_mask_components,
    is_seeded_segmentation_strategy,
    normalize_metal_adaptive_method,
    normalize_metal_segmentation_strategy,
)
from .strategy_contracts import StrategyUnavailableError
from .strategy_registry import IMPLEMENTED_NEW_STRATEGIES, normalize_strategy_parameters, strategy_spec


def image_signature(gray: np.ndarray) -> str:
    digest = hashlib.sha1(memoryview(np.ascontiguousarray(gray))).hexdigest()
    return f"{int(gray.shape[0])}x{int(gray.shape[1])}:{digest}"


@dataclass(slots=True)
class _SegmentationStageCache:
    image_sig: str = ""
    polarity: SemPolarity | None = None
    requested_strategy: str | None = None
    structural_variant: str | None = None
    extra_debug: dict[str, np.ndarray] | None = None
    raw_instance_labels: np.ndarray | None = None
    instance_labels: np.ndarray | None = None
    watershed_key: tuple[float, float, float, int, int, int, float, float, int, int, int, float, float] | None = None
    adaptive_key: tuple[int, float, str] | None = None
    strategy: str | None = None
    gray: np.ndarray | None = None
    raw_segmentation: np.ndarray | None = None
    min_contrast: float | None = None
    contrast_filtered: np.ndarray | None = None
    gap_bridge_px: int | None = None
    speckle_removal_px: int | None = None
    min_component_area: int | None = None
    after_topology: np.ndarray | None = None
    mask: np.ndarray | None = None


# One entry per (image, requested strategy): Auto runs legacy, watershed and local
# candidates on the same frame, and a single per-image entry made each strategy
# evict the previous one, recomputing the raw segmentation on every switch.
_SegmentationCacheKey = tuple[str, str]
_SEGMENTATION_CACHE: dict[_SegmentationCacheKey, _SegmentationStageCache] = {}
_CACHE_LOCK = Lock()
_SEGMENTATION_CACHE_MAX_ITEMS = 16
_SEGMENTATION_CACHE_MAX_BYTES = 256 * 1024 * 1024


def clear_metal_segmentation_cache() -> None:
    with _CACHE_LOCK:
        _SEGMENTATION_CACHE.clear()


def _store_cache_entry(key: _SegmentationCacheKey, entry: _SegmentationStageCache) -> None:
    with _CACHE_LOCK:
        current = _SEGMENTATION_CACHE.pop(key, None)
        if current is not None:
            # Keep the cache entry identity stable for existing observers.
            for field in fields(entry):
                setattr(current, field.name, getattr(entry, field.name))
        _SEGMENTATION_CACHE[key] = current if current is not None else replace(entry)
        while _SEGMENTATION_CACHE and (
            len(_SEGMENTATION_CACHE) > _SEGMENTATION_CACHE_MAX_ITEMS
            or _segmentation_cache_bytes() > _SEGMENTATION_CACHE_MAX_BYTES
        ):
            _SEGMENTATION_CACHE.pop(next(iter(_SEGMENTATION_CACHE)))


def _cached_gray_for_signature(image_sig: str) -> np.ndarray | None:
    """Share one gray copy between the strategy entries of the same image."""
    for (cached_sig, _strategy), cached in _SEGMENTATION_CACHE.items():
        if cached_sig == image_sig and cached.gray is not None:
            return cached.gray
    return None


def _segmentation_cache_bytes() -> int:
    seen: set[int] = set()
    total = 0
    for entry in _SEGMENTATION_CACHE.values():
        for array in (
            entry.gray,
            entry.raw_segmentation,
            entry.contrast_filtered,
            entry.after_topology,
            entry.mask,
            entry.raw_instance_labels,
            entry.instance_labels,
            *(entry.extra_debug or {}).values(),
        ):
            if array is not None and id(array) not in seen:
                seen.add(id(array))
                total += int(array.nbytes)
    return total


def _invalidate_topology(entry: _SegmentationStageCache) -> None:
    entry.gap_bridge_px = None
    entry.speckle_removal_px = None
    entry.min_component_area = None
    entry.after_topology = None
    entry.mask = None


def _invalidate_contrast(entry: _SegmentationStageCache) -> None:
    entry.min_contrast = None
    entry.contrast_filtered = None
    _invalidate_topology(entry)


def _adaptive_block_size(gray: np.ndarray, requested: int) -> int:
    return backend.adaptive_window(gray.shape[:2], requested)


def _adaptive_segmentation_mask(
    gray: np.ndarray,
    *,
    dark_foreground: bool,
    block_size: int = 0,
    c: float = 0.0,
    method: str = "gaussian",
) -> np.ndarray:
    from contour._native import backend

    window = _adaptive_block_size(gray, block_size)
    normalized = normalize_metal_adaptive_method(method)
    return backend.adaptive_segmentation_mask(gray, dark_foreground, window, float(c), normalized)


def render_gradient_field_bgr(gradient_x: np.ndarray, gradient_y: np.ndarray) -> np.ndarray:
    """Encode Sobel direction as hue and magnitude as brightness (no baked arrows)."""
    height, width = int(gradient_x.shape[0]), int(gradient_x.shape[1])
    if height <= 0 or width <= 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    magnitude = cv2.magnitude(gradient_x, gradient_y)
    angle = cv2.phase(gradient_x, gradient_y, angleInDegrees=True)
    hsv = np.empty((height, width, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.clip(angle * 0.5, 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 255
    peak = float(np.max(magnitude)) if magnitude.size else 0.0
    if peak <= 1e-6:
        hsv[:, :, 2] = 0
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    hsv[:, :, 2] = np.clip(magnitude * (255.0 / peak), 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _filter_instance_labels_by_area(
    labels: np.ndarray,
    min_area: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop small instance IDs without merging neighbouring labels."""

    return backend.filter_instances(labels, min_area)


def axis_gradient_debug_images(gray: np.ndarray) -> dict[str, np.ndarray]:
    """Sobel ∂I/∂x, ∂I/∂y and vector-field preview for debug overlay."""
    source = ensure_uint8(gray)
    if source.ndim != 2 or source.size == 0:
        height, width = source.shape[:2] if source.ndim >= 2 else (0, 0)
        empty = np.zeros((height, width), dtype=np.uint8)
        empty_f32 = np.zeros((height, width), dtype=np.float32)
        empty_field = np.zeros((height, width, 3), dtype=np.uint8)
        return {
            "metal_gradient_x": empty,
            "metal_gradient_y": empty,
            "metal_gradient_x_f32": empty_f32,
            "metal_gradient_y_f32": empty_f32,
            "metal_gradient_field": empty_field,
        }
    gradient_x = cv2.Sobel(source, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(source, cv2.CV_32F, 0, 1, ksize=3)
    return {
        "metal_gradient_x": cv2.convertScaleAbs(gradient_x),
        "metal_gradient_y": cv2.convertScaleAbs(gradient_y),
        "metal_gradient_x_f32": gradient_x,
        "metal_gradient_y_f32": gradient_y,
        "metal_gradient_field": render_gradient_field_bgr(gradient_x, gradient_y),
    }


def _segmentation_quality(gray: np.ndarray, mask: np.ndarray) -> float:
    """Prefer connected, edge-aligned masks without near-empty/full flooding."""
    return backend.segmentation_quality(gray, mask)


def _watershed_cache_key(
    config: GradientWatershedConfig,
) -> tuple[float, float, float, int, int, int, float, float, int, int, int, float, float]:
    return (
        float(config.smoothing_sigma),
        float(config.core_margin),
        float(config.groove_margin),
        int(config.rim_probe_px),
        int(config.seed_speckle_px),
        int(config.valley_span_px),
        float(config.valley_depth),
        float(config.random_walker_beta),
        int(config.random_walker_iterations),
        int(config.graph_cut_iterations),
        int(config.reconstruction_erode_px),
        float(config.boundary_relief),
        float(config.boundary_background_sigma),
    )


def _segment(
    gray: np.ndarray,
    *,
    strategy: str,
    watershed_config: GradientWatershedConfig | None = None,
    adaptive_block_size: int = 0,
    adaptive_c: float = 0.0,
    adaptive_method: str = "gaussian",
) -> tuple[np.ndarray, SemPolarity, str]:
    if is_seeded_segmentation_strategy(strategy):
        mask = seeded_segmentation_mask(
            gray,
            strategy,
            watershed_config or GradientWatershedConfig(),
        )
        return mask, SemPolarity.BRIGHT_FOREGROUND, strategy
    mask, dark, selected = backend.segment_intensity(
        gray, strategy, adaptive_block_size, adaptive_c, normalize_metal_adaptive_method(adaptive_method) == "mean"
    )
    return mask, SemPolarity.DARK_FOREGROUND if dark else SemPolarity.BRIGHT_FOREGROUND, selected


def _apply_minimum_contrast(
    gray: np.ndarray,
    raw_mask: np.ndarray,
    *,
    polarity: SemPolarity,
    min_contrast: float,
) -> np.ndarray:
    """Build pixel candidates from the requested source-to-background contrast."""
    return backend.minimum_contrast(
        gray, ensure_binary_mask(raw_mask), polarity == SemPolarity.DARK_FOREGROUND, min_contrast
    )


def _retain_seeded_contrast_components(
    contrast_mask: np.ndarray,
    raw_mask: np.ndarray,
    *,
    min_seed_pixels: int = 3,
) -> np.ndarray:
    """Keep weak-contrast regions connected to a reliable segmentation seed."""
    return backend.seeded_components(
        ensure_binary_mask(contrast_mask), ensure_binary_mask(raw_mask), max(1, int(min_seed_pixels))
    )


def build_metal_segmentation_mask_staged(
    gray: np.ndarray,
    config: MetalSegmentationConfig,
    *,
    include_debug: bool = True,
) -> MetalSegmentationResult:
    """Run segmentation stages with per-image cache (later stages reuse earlier work).

    ``include_debug=False`` skips building the debug images and returns a
    ``debug_factory`` that builds the same dict on demand instead.
    """
    g0 = ensure_uint8(gray)
    if g0.size == 0:
        z = np.zeros_like(g0)
        return MetalSegmentationResult(
            mask=z,
            preprocessed=z,
            raw_segmentation=z,
            after_topology=z,
            strategy=normalize_metal_segmentation_strategy(config.segmentation_strategy),
            polarity=SemPolarity.AUTO,
        )

    requested_strategy = normalize_metal_segmentation_strategy(config.segmentation_strategy)
    if requested_strategy in IMPLEMENTED_NEW_STRATEGIES:
        from .features import build_metal_structural_features

        parameters = normalize_strategy_parameters(
            requested_strategy,
            config.strategy_parameters.get(requested_strategy),
        )
        feature_started = perf_counter()
        features = build_metal_structural_features(
            g0,
            smoothing_sigma=float(parameters.get("contour_smoothing_sigma", 1.0)),
            orientation_smoothing_sigma=float(parameters.get("orientation_smoothing_sigma", 2.0)),
        )
        feature_build_ms = (perf_counter() - feature_started) * 1000.0
        backend = strategy_spec(requested_strategy).load_backend()
        if backend is None:
            raise StrategyUnavailableError(f"{requested_strategy} backend is unavailable")
        strategy_result = backend(g0, features, parameters)
        timings_ms = dict(strategy_result.timings_ms)
        backend_total_ms = float(timings_ms.get("total", 0.0))
        timings_ms["feature_build"] = feature_build_ms
        timings_ms["total"] = feature_build_ms + backend_total_ms
        instance_labels = strategy_result.instance_labels
        if instance_labels is not None:
            instance_labels, mask = _filter_instance_labels_by_area(
                instance_labels,
                int(config.min_component_area),
            )
        else:
            mask = filter_mask_components(strategy_result.binary_mask, int(config.min_component_area))
        debug = {
            "metal_source_gray": g0,
            "metal_preprocessed": g0,
            "metal_raw_segmentation": ensure_binary_mask(strategy_result.binary_mask),
            "metal_after_topology": ensure_binary_mask(mask),
            "metal_threshold_mask": ensure_binary_mask(strategy_result.binary_mask),
            **axis_gradient_debug_images(g0),
            **strategy_result.debug_images,
        }
        return MetalSegmentationResult(
            mask=ensure_binary_mask(mask),
            preprocessed=g0,
            raw_segmentation=ensure_binary_mask(strategy_result.binary_mask),
            after_topology=ensure_binary_mask(mask),
            strategy=requested_strategy,
            polarity=SemPolarity.BRIGHT_FOREGROUND,
            debug_images=debug,
            instance_labels=instance_labels,
            boundary_map=strategy_result.boundary_map,
            confidence_map=strategy_result.confidence_map,
            debug_data=dict(strategy_result.debug_data),
            timings_ms=timings_ms,
        )

    sig = image_signature(g0)
    cache_key = (sig, requested_strategy)
    # Copy only the lightweight stage record. Calculations run outside
    # the lock and share immutable arrays until a stage is replaced.
    with _CACHE_LOCK:
        cached = _SEGMENTATION_CACHE.get(cache_key)
        entry = (
            replace(cached)
            if cached is not None
            else _SegmentationStageCache(image_sig=sig, gray=_cached_gray_for_signature(sig))
        )
    if entry.gray is None:
        entry.gray = g0.copy()

    watershed_config = gradient_watershed_config_from_object(config)
    watershed_key = _watershed_cache_key(watershed_config)
    structural_variant = str(getattr(config, "structural_variant", "s2") or "s2")
    adaptive_key = (
        max(0, min(255, int(config.adaptive_block_size))),
        float(config.adaptive_c),
        normalize_metal_adaptive_method(config.adaptive_method),
    )
    if (
        entry.raw_segmentation is None
        or entry.requested_strategy != requested_strategy
        or entry.structural_variant != structural_variant
        or entry.watershed_key != watershed_key
        or entry.adaptive_key != adaptive_key
    ):
        raise_if_preview_cancelled()
        extra_debug: dict[str, np.ndarray] = {}
        if requested_strategy == "structural_watershed":
            from .structural_watershed import (
                run_structural_watershed,
                structural_watershed_config_from_object,
            )

            structural_result = run_structural_watershed(
                g0,
                watershed_config,
                structural_watershed_config_from_object(config),
            )
            raw = structural_result.mask
            polarity = SemPolarity.BRIGHT_FOREGROUND
            selected_strategy = "structural_watershed"
            extra_debug = dict(structural_result.debug_images)
            instance_labels = structural_result.instance_labels
        else:
            raw, polarity, selected_strategy = _segment(
                g0,
                strategy=requested_strategy,
                watershed_config=watershed_config,
                adaptive_block_size=adaptive_key[0],
                adaptive_c=adaptive_key[1],
                adaptive_method=adaptive_key[2],
            )
            instance_labels = None
        entry.polarity = polarity
        entry.requested_strategy = requested_strategy
        entry.structural_variant = structural_variant
        entry.watershed_key = watershed_key
        entry.adaptive_key = adaptive_key
        entry.strategy = selected_strategy
        entry.raw_segmentation = raw
        entry.extra_debug = extra_debug
        entry.raw_instance_labels = instance_labels
        entry.instance_labels = instance_labels
        _invalidate_contrast(entry)

    assert entry.polarity is not None
    min_contrast = max(1.0, min(255.0, float(config.min_contrast)))
    if entry.contrast_filtered is None or entry.min_contrast != min_contrast:
        raise_if_preview_cancelled()
        if is_seeded_segmentation_strategy(requested_strategy):
            # Seeded algorithms already decided metal vs substrate per region; a
            # global contrast cut would discard the mid-grey fill they recovered.
            entry.contrast_filtered = ensure_binary_mask(entry.raw_segmentation)
        else:
            entry.contrast_filtered = _apply_minimum_contrast(
                g0,
                entry.raw_segmentation,
                polarity=entry.polarity,
                min_contrast=min_contrast,
            )
        entry.min_contrast = min_contrast
        _invalidate_topology(entry)

    topo_key = (
        int(config.gap_bridge_px),
        int(config.speckle_removal_px),
        int(config.min_component_area),
    )
    if (
        entry.after_topology is None
        or entry.gap_bridge_px != topo_key[0]
        or entry.speckle_removal_px != topo_key[1]
        or entry.min_component_area != topo_key[2]
    ):
        raise_if_preview_cancelled()
        from .structural_watershed import INSTANCE_IDENTITY_VARIANTS

        if (
            requested_strategy == "structural_watershed"
            and structural_variant in INSTANCE_IDENTITY_VARIANTS
            and entry.raw_instance_labels is not None
        ):
            filtered_labels, after_topo = _filter_instance_labels_by_area(
                entry.raw_instance_labels,
                int(config.min_component_area),
            )
            entry.instance_labels = filtered_labels
            mask = after_topo
        else:
            after_topo = apply_topology_repair(entry.contrast_filtered, config)
            after_topo = _retain_seeded_contrast_components(
                after_topo,
                entry.raw_segmentation,
            )
            mask = filter_mask_components(after_topo, int(config.min_component_area))
        entry.gap_bridge_px = topo_key[0]
        entry.speckle_removal_px = topo_key[1]
        entry.min_component_area = topo_key[2]
        entry.after_topology = after_topo
        entry.mask = mask

    assert entry.gray is not None
    assert entry.raw_segmentation is not None
    assert entry.contrast_filtered is not None
    assert entry.after_topology is not None
    assert entry.mask is not None
    assert entry.polarity is not None

    _store_cache_entry(cache_key, entry)

    # Capture the stage arrays now: a later call may replace them on the entry.
    stage_gray = entry.gray
    stage_raw = entry.raw_segmentation
    stage_after_topology = entry.after_topology
    stage_threshold = entry.contrast_filtered
    stage_extra = dict(entry.extra_debug or {})

    def build_debug() -> dict[str, np.ndarray]:
        return {
            "metal_source_gray": stage_gray,
            "metal_preprocessed": stage_gray,
            "metal_raw_segmentation": ensure_binary_mask(stage_raw),
            "metal_after_topology": ensure_binary_mask(stage_after_topology),
            "metal_threshold_mask": ensure_binary_mask(stage_threshold),
            **axis_gradient_debug_images(stage_gray),
            **stage_extra,
        }

    return MetalSegmentationResult(
        mask=ensure_binary_mask(entry.mask),
        preprocessed=entry.gray,
        raw_segmentation=ensure_binary_mask(entry.raw_segmentation),
        after_topology=ensure_binary_mask(entry.after_topology),
        strategy=entry.strategy or requested_strategy,
        polarity=entry.polarity,
        debug_images=build_debug() if include_debug else {},
        instance_labels=entry.instance_labels,
        debug_factory=None if include_debug else build_debug,
    )
