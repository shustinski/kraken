from __future__ import annotations

import cv2
import numpy as np
import pytest

from contour.application.metal_filters import METAL_FILTER_KEYS
from contour.application.processing import ContourExtractionSettings
from contour.contour_extractor import extract_polygons
from contour.domain import PolygonData
from contour.domain.polygon_ring import is_valid_closed_polygon_ring
from contour.ui.metal_presets import noisy_sem_metal_preset_payload, standard_metal_preset_payload
from contour.vision.metal_recovery import MetalRecoveryConfig, detect_metalization
from contour.vision.metal_recovery.detector import (
    MetalDetectionResult,
    _directionally_bridge_mask,
    _prefer_contrast_refined_legacy,
    _stable_local_refinement,
    build_metal_extraction_mask,
    contour_extraction_settings_from_metal,
)
from contour.vision.metal_recovery.settings_bridge import metal_recovery_config_from_settings


def test_detect_metalization_finds_bright_bar() -> None:
    img = np.zeros((120, 160), dtype=np.uint8)
    img[40:45, 20:140] = 240
    cfg = MetalRecoveryConfig(
        min_width_px=3.0,
        min_length_px=20.0,
        min_area=30.0,
        min_perimeter=20.0,
        gap_bridge_px=2,
        segmentation_strategy="legacy_otsu",
    )
    result = detect_metalization(img, cfg)
    assert result.accepted, "expected at least one accepted trace"
    assert result.debug_images.get("metal_binary_mask") is not None


@pytest.mark.parametrize("strategy", ["gradient_watershed", "auto"])
def test_deferred_debug_preserves_recognition_without_building_debug(strategy: str) -> None:
    img = np.zeros((80, 120), dtype=np.uint8)
    img[20:60, 20:100] = 200
    config = MetalRecoveryConfig(segmentation_strategy=strategy, min_area=20.0, min_perimeter=10.0)

    regular = detect_metalization(img, config)
    deferred = detect_metalization(img, config, defer_debug=True)

    assert [polygon.to_dict() for polygon in deferred.accepted] == [
        polygon.to_dict() for polygon in regular.accepted
    ]
    assert "metal_binary_mask" in deferred.debug_images
    assert "metal_gradient_x" not in deferred.debug_images


def test_detect_metalization_includes_axis_gradient_debug_images() -> None:
    img = np.zeros((48, 64), dtype=np.uint8)
    img[:, 24:40] = 240
    result = detect_metalization(
        img,
        MetalRecoveryConfig(
            min_width_px=3.0,
            min_length_px=10.0,
            min_area=20.0,
            min_perimeter=10.0,
            segmentation_strategy="legacy_otsu",
        ),
    )
    gradient_x = result.debug_images["metal_gradient_x"]
    gradient_y = result.debug_images["metal_gradient_y"]
    gradient_field = result.debug_images["metal_gradient_field"]
    gradient_x_f32 = result.debug_images["metal_gradient_x_f32"]
    gradient_y_f32 = result.debug_images["metal_gradient_y_f32"]
    assert gradient_x.shape == img.shape
    assert gradient_y.shape == img.shape
    assert gradient_x.dtype == np.uint8
    assert gradient_y.dtype == np.uint8
    assert gradient_x_f32.shape == img.shape
    assert gradient_y_f32.shape == img.shape
    assert gradient_x_f32.dtype == np.float32
    assert gradient_y_f32.dtype == np.float32
    assert int(gradient_x.max()) > int(gradient_y.max())
    assert gradient_field.shape == (img.shape[0], img.shape[1], 3)
    assert gradient_field.dtype == np.uint8
    assert int(gradient_field.max()) > 0
    assert not np.all(gradient_field > 250, axis=2).any()


def test_hierarchy_mode_full_preserves_holes() -> None:
    img = np.zeros((120, 120), dtype=np.uint8)
    img[20:100, 20:100] = 240
    img[45:75, 45:75] = 0
    base = dict(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=20.0,
        gap_bridge_px=1,
        min_polygon_angle_deg=0.0,
    )

    external = detect_metalization(img, MetalRecoveryConfig(**base, retrieval_external_only=True))
    full = detect_metalization(img, MetalRecoveryConfig(**base, retrieval_external_only=False))

    assert not any(polygon.is_hole for polygon in external.accepted)
    holes = [polygon for polygon in full.accepted if polygon.is_hole]
    assert holes
    assert all(hole.parent_id is not None for hole in holes)


def test_full_hierarchy_setting_uses_tree_retrieval() -> None:
    settings = ContourExtractionSettings(
        metal_hierarchy_mode="full",
        retrieval_mode="RETR_EXTERNAL",
    )

    cfg = metal_recovery_config_from_settings(settings)

    assert not cfg.retrieval_external_only
    assert cfg.retrieval_mode == "RETR_TREE"


def test_full_hierarchy_rejects_dark_metal_interior_but_keeps_true_hole() -> None:
    segmentation = np.zeros((140, 260), dtype=np.uint8)
    source = np.full_like(segmentation, 20)
    for x_start in (20, 140):
        segmentation[20:120, x_start : x_start + 100] = 240
        segmentation[45:95, x_start + 25 : x_start + 75] = 0
        source[20:120, x_start : x_start + 100] = 220
    source[45:95, 45:95] = 20
    source[45:95, 165:215] = 170
    config = MetalRecoveryConfig(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=20.0,
        gap_bridge_px=0,
        min_polygon_angle_deg=0.0,
        min_inner_hole_area=20.0,
    )

    result = detect_metalization(segmentation, config, source_image=source)

    holes = [polygon for polygon in result.accepted if polygon.is_hole]
    assert len(holes) == 1
    assert holes[0].bbox[0] < 100


def test_hole_source_contrast_settings_change_accepted_holes() -> None:
    segmentation = np.zeros((140, 140), dtype=np.uint8)
    source = np.full_like(segmentation, 20)
    segmentation[20:120, 20:120] = 240
    segmentation[45:95, 45:95] = 0
    source[20:120, 20:120] = 220
    source[45:95, 45:95] = 20
    base = dict(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=20.0,
        gap_bridge_px=0,
        min_polygon_angle_deg=0.0,
        min_inner_hole_area=20.0,
    )

    strict = detect_metalization(
        segmentation,
        MetalRecoveryConfig(**base, min_hole_source_contrast=250.0),
        source_image=source,
    )
    permissive = detect_metalization(
        segmentation,
        MetalRecoveryConfig(**base, min_hole_source_contrast=8.0),
        source_image=source,
    )

    assert sum(polygon.is_hole for polygon in strict.accepted) == 0
    assert sum(polygon.is_hole for polygon in permissive.accepted) == 1
    assert permissive.debug_images["metal_filtered_mask"][70, 70] == 0


def test_hole_containing_a_conductor_survives_strict_source_contrast() -> None:
    # The gap holds a separate conductor, so it cannot be a dark spot inside metal;
    # dropping it would fill the frame solid over the inner conductor.
    segmentation = np.zeros((160, 160), dtype=np.uint8)
    source = np.full_like(segmentation, 20)
    segmentation[20:140, 20:140] = 240
    segmentation[45:115, 45:115] = 0
    segmentation[60:100, 75:85] = 240
    source[20:140, 20:140] = 60
    source[45:115, 45:115] = 45
    source[60:100, 75:85] = 220
    config = MetalRecoveryConfig(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=20.0,
        gap_bridge_px=0,
        min_polygon_angle_deg=0.0,
        min_inner_hole_area=20.0,
        min_object_source_contrast=0.0,
        min_object_rim_contrast=0.0,
        min_hole_source_contrast=250.0,
    )

    result = detect_metalization(segmentation, config, source_image=source)

    holes = [polygon for polygon in result.accepted if polygon.is_hole]
    assert len(holes) == 1
    filtered = result.debug_images["metal_filtered_mask"]
    assert filtered[50, 50] == 0
    assert filtered[80, 80] == 255


def test_hole_filter_uses_local_contrast_when_wide_parent_is_below_otsu() -> None:
    segmentation = np.zeros((180, 300), dtype=np.uint8)
    segmentation[20:150, 20:190] = 240
    segmentation[50:120, 60:150] = 0
    source = np.full_like(segmentation, 20)
    source[20:150, 20:190] = 80
    source[50:120, 60:150] = 20
    source[30:140, 230:290] = 220
    config = MetalRecoveryConfig(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=10.0,
        gap_bridge_px=0,
        min_polygon_angle_deg=0.0,
        min_inner_hole_area=20.0,
        min_object_source_contrast=0.0,
        min_hole_source_contrast=8.0,
        min_hole_source_contrast_fraction=0.2,
    )

    result = detect_metalization(segmentation, config, source_image=source)

    assert sum(polygon.is_hole for polygon in result.accepted) == 1


def test_object_filtering_preserves_hole_parent_and_mask_cutout() -> None:
    segmentation = np.zeros((200, 300), dtype=np.uint8)
    source = np.full_like(segmentation, 20)
    segmentation[130:180, 230:280] = 240
    source[130:180, 230:280] = 28
    segmentation[20:120, 20:180] = 240
    segmentation[45:95, 65:135] = 0
    source[20:120, 20:180] = 180
    source[45:95, 65:135] = 20
    config = MetalRecoveryConfig(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=10.0,
        gap_bridge_px=0,
        min_polygon_angle_deg=0.0,
        min_inner_hole_area=20.0,
        min_object_source_contrast=12.0,
        min_hole_source_contrast_fraction=0.2,
    )

    result = detect_metalization(segmentation, config, source_image=source)

    conductor = next(polygon for polygon in result.accepted if not polygon.is_hole)
    hole = next(polygon for polygon in result.accepted if polygon.is_hole)
    assert hole.parent_id == conductor.id
    assert result.debug_images["metal_filtered_mask"][70, 100] == 0


def test_hole_source_contrast_settings_reach_recovery_config() -> None:
    settings = ContourExtractionSettings(
        metal_min_hole_source_contrast=12.5,
        metal_min_hole_source_contrast_fraction=0.2,
    )

    config = metal_recovery_config_from_settings(settings)

    assert config.min_hole_source_contrast == pytest.approx(12.5)
    assert config.min_hole_source_contrast_fraction == pytest.approx(0.2)


def test_object_source_contrast_rejects_dark_shadow_island() -> None:
    segmentation = np.zeros((100, 180), dtype=np.uint8)
    segmentation[25:75, 20:70] = 240
    segmentation[25:75, 110:160] = 240
    source = np.full_like(segmentation, 40)
    source[25:75, 20:70] = 220
    source[25:75, 110:160] = 48
    base = dict(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=20.0,
        gap_bridge_px=0,
        min_polygon_angle_deg=0.0,
    )

    filtered = detect_metalization(
        segmentation,
        MetalRecoveryConfig(**base, min_object_source_contrast=12.0),
        source_image=source,
    )
    unfiltered = detect_metalization(
        segmentation,
        MetalRecoveryConfig(**base, min_object_source_contrast=0.0),
        source_image=source,
    )

    assert sum(not polygon.is_hole for polygon in filtered.accepted) == 1
    assert sum(not polygon.is_hole for polygon in unfiltered.accepted) == 2


def test_object_source_contrast_keeps_large_conductor_with_bright_rim() -> None:
    segmentation = np.zeros((400, 400), dtype=np.uint8)
    segmentation[80:320, 50:350] = 240
    source = np.full_like(segmentation, 40)
    source[80:320, 50:350] = 45
    cv2.rectangle(source, (50, 80), (349, 319), 120, thickness=2)
    config = MetalRecoveryConfig(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        min_area=20.0,
        min_perimeter=20.0,
        gap_bridge_px=0,
        min_polygon_angle_deg=0.0,
        min_object_source_contrast=12.0,
    )

    result = detect_metalization(segmentation, config, source_image=source)

    assert sum(not polygon.is_hole for polygon in result.accepted) == 1


def test_object_source_contrast_setting_reaches_recovery_config() -> None:
    config = metal_recovery_config_from_settings(
        ContourExtractionSettings(
            metal_enabled_filters=METAL_FILTER_KEYS,
            metal_min_object_source_contrast=17.5,
            metal_min_object_rim_contrast=41.0,
            metal_min_object_rim_area_fraction=0.002,
            metal_auto_source_contrast_step=6.0,
            metal_auto_directional_gap_bridge_px=4,
            metal_auto_directional_gap_min_source_intensity=52.0,
        )
    )

    assert config.min_object_source_contrast == pytest.approx(17.5)
    assert config.min_object_rim_contrast == pytest.approx(41.0)
    assert config.min_object_rim_area_fraction == pytest.approx(0.002)
    assert config.auto_source_contrast_step == pytest.approx(6.0)
    assert config.auto_directional_gap_bridge_px == 4
    assert config.auto_directional_gap_min_source_intensity == pytest.approx(52.0)


def test_only_area_and_point_filters_are_on_by_default() -> None:
    config = metal_recovery_config_from_settings(
        ContourExtractionSettings(
            metal_min_area=70.0,
            metal_max_area=5000.0,
            min_points=5,
            metal_min_trace_width_px=9.0,
            metal_max_trace_width_px=30.0,
            metal_min_trace_length_px=12.0,
            metal_min_perimeter=40.0,
            metal_max_perimeter=900.0,
            min_polygon_angle=25.0,
            metal_min_object_source_contrast=17.5,
        )
    )

    assert config.min_area == pytest.approx(70.0)
    assert config.max_area == pytest.approx(5000.0)
    assert config.min_points == 5
    assert config.min_width_px == 0.0
    assert config.max_width_px is None
    assert config.min_length_px == 0.0
    assert config.min_perimeter == 0.0
    assert config.max_perimeter is None
    assert config.min_polygon_angle_deg == 0.0
    assert config.min_object_source_contrast == 0.0
    assert config.min_object_rim_contrast is None
    assert config.min_object_rim_area_fraction is None


def test_switching_area_filter_off_drops_area_thresholds() -> None:
    config = metal_recovery_config_from_settings(
        ContourExtractionSettings(metal_enabled_filters=("min_points",), metal_min_area=70.0, metal_min_object_area=70.0)
    )

    assert config.min_area == 0.0
    assert config.min_component_area == 0.0


def test_enabled_metal_filters_survive_settings_round_trip() -> None:
    settings = ContourExtractionSettings(metal_enabled_filters=("min_trace_width", "min_area"))

    restored = ContourExtractionSettings.from_dict(settings.to_dict())

    assert restored.metal_enabled_filters == ("min_area", "min_trace_width")
    assert ContourExtractionSettings.from_dict({}).metal_enabled_filters == ("min_area", "max_area", "min_points")


def test_disabled_width_filter_keeps_thin_conductor() -> None:
    img = np.zeros((120, 160), dtype=np.uint8)
    img[40:43, 20:140] = 240
    base = dict(
        segmentation_strategy="legacy_otsu",
        min_area=30.0,
        min_perimeter=20.0,
        gap_bridge_px=0,
        min_length_px=0.0,
    )

    strict = detect_metalization(img, MetalRecoveryConfig(**base, min_width_px=8.0))
    relaxed = detect_metalization(img, MetalRecoveryConfig(**base, min_width_px=0.0))

    assert not strict.accepted
    assert relaxed.accepted


def test_metal_recovery_config_preserves_zero_gap_bridge() -> None:
    settings = ContourExtractionSettings(metal_gap_bridge_px=0, metal_speckle_removal_px=3)
    cfg = metal_recovery_config_from_settings(settings)
    assert cfg.gap_bridge_px == 0
    assert cfg.speckle_removal_px == 3


def test_contour_extraction_settings_map_to_extract_polygons() -> None:
    cfg = MetalRecoveryConfig(
        epsilon_simplify=1.5,
        min_area=50.0,
        min_perimeter=20.0,
        min_width_px=4.0,
        retrieval_external_only=True,
        approximation_enabled=True,
    )
    settings = contour_extraction_settings_from_metal(cfg)
    assert settings.epsilon == pytest.approx(1.5)
    assert settings.retrieval_mode == "RETR_EXTERNAL"
    assert settings.min_polygon_width_px == pytest.approx(4.0)


def test_bowtie_ring_repaired_in_extract_polygons() -> None:
    import cv2

    raw = np.array([[[0, 0]], [[20, 0]], [[20, 20]], [[0, 20]]], dtype=np.int32)
    mask = np.zeros((22, 22), dtype=np.uint8)
    cv2.drawContours(mask, [raw], -1, 255, thickness=-1)
    polygons = extract_polygons(
        mask,
        ContourExtractionSettings(
            epsilon=0.0,
            min_polygon_angle=0.0,
            object_type="conductor",
            output_mode="polygon",
        ),
    )
    assert polygons
    assert is_valid_closed_polygon_ring(polygons[0].points)



def test_min_length_filters_short_traces() -> None:
    img = np.zeros((80, 120), dtype=np.uint8)
    img[38:42, 10:70] = 235
    short = detect_metalization(
        img,
        MetalRecoveryConfig(min_length_px=80.0, min_area=5.0, min_perimeter=5.0, min_width_px=1.0),
    )
    long_ok = detect_metalization(
        img,
        MetalRecoveryConfig(min_length_px=20.0, min_area=5.0, min_perimeter=5.0, min_width_px=1.0),
    )
    assert not [p for p in short.accepted if not p.is_hole]
    assert [p for p in long_ok.accepted if not p.is_hole]


def test_max_area_rejects_large_blob() -> None:
    img = np.zeros((100, 100), dtype=np.uint8)
    img[30:70, 30:70] = 250
    cfg = MetalRecoveryConfig(
        segmentation_strategy="legacy_otsu",
        min_width_px=2.0,
        max_area=500.0,
        min_area=50.0,
        min_perimeter=30.0,
        gap_bridge_px=2,
    )
    result = detect_metalization(img, cfg)
    conductors = [polygon for polygon in result.accepted if polygon.category == "conductor" and not polygon.is_hole]
    assert not conductors


def _noisy_sem_synthetic() -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.zeros((160, 200), dtype=np.uint8)
    img[60:68, 30:170] = 210
    noise = rng.integers(0, 55, size=img.shape, dtype=np.uint8)
    return np.clip(img.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)


def test_minimum_contrast_recovers_otsu_omissions_at_or_above_threshold() -> None:
    from contour.vision.metal_recovery.pipeline_stages import _apply_minimum_contrast
    from contour.vision.schemas import SemPolarity

    gray = np.array([[100, 100, 130, 170]], dtype=np.uint8)
    raw_mask = np.array([[0, 0, 0, 255]], dtype=np.uint8)

    filtered = _apply_minimum_contrast(
        gray,
        raw_mask,
        polarity=SemPolarity.BRIGHT_FOREGROUND,
        min_contrast=30.0,
    )

    assert filtered.tolist() == [[0, 0, 255, 255]]


def test_minimum_contrast_recovers_textured_low_contrast_region() -> None:
    from contour.vision.metal_recovery.pipeline_stages import _apply_minimum_contrast
    from contour.vision.schemas import SemPolarity

    gray = np.full((80, 120), 100, dtype=np.uint8)
    texture = np.indices((40, 80)).sum(axis=0) % 2
    gray[20:60, 20:100] = np.where(texture == 0, 98, 108)
    raw_mask = np.zeros_like(gray)
    raw_mask[20:60, 99] = 255

    filtered = _apply_minimum_contrast(
        gray,
        raw_mask,
        polarity=SemPolarity.BRIGHT_FOREGROUND,
        min_contrast=2.0,
    )

    assert np.count_nonzero(filtered[24:56, 24:96]) / (32 * 72) > 0.95


def test_minimum_contrast_discards_unseeded_noise_components() -> None:
    from contour.vision.metal_recovery.pipeline_stages import _retain_seeded_contrast_components

    candidates = np.zeros((30, 60), dtype=np.uint8)
    candidates[5:20, 5:25] = 255
    candidates[5:20, 35:55] = 255
    raw_mask = np.zeros_like(candidates)
    raw_mask[10, 10:13] = 255

    filtered = _retain_seeded_contrast_components(candidates, raw_mask)

    assert np.all(filtered[5:20, 5:25] == 255)
    assert np.all(filtered[5:20, 35:55] == 0)


def test_lower_minimum_contrast_grows_mask_even_when_fragments_merge() -> None:
    import cv2

    from contour.vision.metal_recovery.pipeline_stages import _apply_minimum_contrast
    from contour.vision.schemas import SemPolarity

    gray = np.full((40, 80), 100, dtype=np.uint8)
    gray[10:30, 10:30] = 170
    gray[10:30, 50:70] = 170
    gray[18:22, 30:50] = 120
    raw_mask = np.zeros_like(gray)
    raw_mask[10:30, 10:30] = 255
    raw_mask[10:30, 50:70] = 255

    strict = _apply_minimum_contrast(
        gray,
        raw_mask,
        polarity=SemPolarity.BRIGHT_FOREGROUND,
        min_contrast=50.0,
    )
    permissive = _apply_minimum_contrast(
        gray,
        raw_mask,
        polarity=SemPolarity.BRIGHT_FOREGROUND,
        min_contrast=10.0,
    )

    strict_components, _ = cv2.connectedComponents((strict > 0).astype(np.uint8), connectivity=8)
    permissive_components, _ = cv2.connectedComponents(
        (permissive > 0).astype(np.uint8), connectivity=8
    )
    assert np.count_nonzero(permissive) > np.count_nonzero(strict)
    assert permissive_components - 1 < strict_components - 1


def test_minimum_contrast_makes_recognition_mask_monotonically_smaller() -> None:
    from contour.vision.metal_recovery.pipeline_stages import clear_metal_segmentation_cache

    clear_metal_segmentation_cache()
    img = _noisy_sem_synthetic()
    areas: list[int] = []
    for min_contrast in (1, 180, 230):
        cfg = MetalRecoveryConfig(
            min_contrast=float(min_contrast),
            gap_bridge_px=4,
            speckle_removal_px=2,
            min_width_px=3.0,
        )
        mask, _ = build_metal_extraction_mask(img, cfg)
        areas.append(int(np.count_nonzero(mask)))
    assert areas[0] > 0
    assert areas[0] >= areas[1] >= areas[2]
    assert areas[0] > areas[2]


def test_topology_stage_reuses_otsu_cache() -> None:
    from contour.vision.metal_recovery.pipeline_stages import (
        _SEGMENTATION_CACHE,
        clear_metal_segmentation_cache,
    )

    clear_metal_segmentation_cache()
    img = _noisy_sem_synthetic()
    base = MetalRecoveryConfig(min_contrast=1.0, gap_bridge_px=1, speckle_removal_px=0, min_width_px=3.0)
    build_metal_extraction_mask(img, base)
    sig = next(iter(_SEGMENTATION_CACHE))
    entry = _SEGMENTATION_CACHE[sig]
    raw_before = entry.raw_segmentation.copy()
    build_metal_extraction_mask(
        img,
        MetalRecoveryConfig(min_contrast=1.0, gap_bridge_px=5, speckle_removal_px=0, min_width_px=3.0),
    )
    assert entry.raw_segmentation is not None
    assert np.array_equal(entry.raw_segmentation, raw_before)
    assert entry.gap_bridge_px == 5


def test_strategy_switch_keeps_other_strategy_segmentation_cached() -> None:
    from contour.vision.metal_recovery.pipeline_stages import (
        _SEGMENTATION_CACHE,
        clear_metal_segmentation_cache,
    )

    clear_metal_segmentation_cache()
    img = _noisy_sem_synthetic()
    legacy = MetalRecoveryConfig(segmentation_strategy="legacy_otsu", use_wide_conductor_gradient=False)
    watershed = MetalRecoveryConfig(
        segmentation_strategy="gradient_watershed",
        use_wide_conductor_gradient=True,
    )
    build_metal_extraction_mask(img, legacy)
    legacy_raw = next(iter(_SEGMENTATION_CACHE.values())).raw_segmentation
    build_metal_extraction_mask(img, watershed)
    build_metal_extraction_mask(img, legacy)

    assert len(_SEGMENTATION_CACHE) == 2
    legacy_entries = [entry for entry in _SEGMENTATION_CACHE.values() if entry.requested_strategy == "legacy_otsu"]
    assert len(legacy_entries) == 1
    assert legacy_entries[0].raw_segmentation is legacy_raw
    grays = {id(entry.gray) for entry in _SEGMENTATION_CACHE.values()}
    assert len(grays) == 1


def test_auto_detection_builds_full_debug_images_only_for_selected_result() -> None:
    from contour.vision.metal_recovery.detector_parts.detect_metalization_explicit import (
        _detect_metalization_explicit,
    )
    from contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal import (
        materialize_debug_images,
    )

    img = _noisy_sem_synthetic()
    config = MetalRecoveryConfig(segmentation_strategy="legacy_otsu", use_wide_conductor_gradient=False)
    eager = _detect_metalization_explicit(img, config)
    deferred = _detect_metalization_explicit(img, config, defer_debug=True)

    assert set(deferred.debug_images) == {"metal_binary_mask", "metal_filtered_mask"}
    materialize_debug_images(deferred)
    assert deferred.deferred_debug is None
    assert list(deferred.debug_images) == list(eager.debug_images)
    for key, value in eager.debug_images.items():
        assert np.array_equal(deferred.debug_images[key], value), key

    auto = detect_metalization(img, MetalRecoveryConfig())
    assert auto.deferred_debug is None
    assert "metal_contours_raw" in auto.debug_images
    assert "metal_gradient_field" in auto.debug_images


def test_filter_mask_components_drops_only_small_components() -> None:
    from contour.vision.metal_recovery.segmentation import filter_mask_components

    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[2:4, 2:4] = 255
    mask[10:20, 10:20] = 1
    mask[30:32, 5:35] = 255

    filtered = filter_mask_components(mask, 50)

    assert filtered.dtype == np.uint8
    assert not filtered[2:4, 2:4].any()
    assert (filtered[10:20, 10:20] == 255).all()
    assert (filtered[30:32, 5:35] == 255).all()
    assert int(np.count_nonzero(filtered)) == 100 + 60


def test_noisy_sem_preset_finds_trace_on_synthetic() -> None:
    settings = ContourExtractionSettings.from_dict(noisy_sem_metal_preset_payload())
    cfg = metal_recovery_config_from_settings(settings)
    cfg = MetalRecoveryConfig(
        **{**cfg.to_snapshot(), "min_width_px": 4.0, "min_area": 30.0}
    )
    result = detect_metalization(_noisy_sem_synthetic(), cfg)
    assert result.accepted
    assert result.params_snapshot["auto_selected_strategy"] in {
        "legacy_otsu",
        "legacy_otsu_contrast_refined",
        "gradient_watershed",
        "legacy_otsu_extended_separators",
    }


def test_standard_preset_uses_automatic_topology_control() -> None:
    assert standard_metal_preset_payload()["metal_segmentation_strategy"] == "auto"
    assert standard_metal_preset_payload()["metal_auto_contrast_step"] == pytest.approx(10.0)
    assert standard_metal_preset_payload()["metal_auto_source_contrast_step"] == pytest.approx(4.0)
    assert standard_metal_preset_payload()["metal_auto_directional_gap_bridge_px"] == 3
    assert standard_metal_preset_payload()[
        "metal_auto_directional_gap_min_source_intensity"
    ] == pytest.approx(45.0)
    assert standard_metal_preset_payload()["metal_min_object_rim_contrast"] == pytest.approx(36.0)
    assert standard_metal_preset_payload()["metal_min_object_rim_area_fraction"] == pytest.approx(0.001)


def test_auto_contrast_refinement_requires_stable_count_and_better_watershed_agreement() -> None:
    legacy_mask = np.zeros((40, 60), dtype=np.uint8)
    legacy_mask[8:32, 5:55] = 255
    refined_mask = legacy_mask.copy()
    refined_mask[8:32, 29:31] = 0
    watershed_mask = refined_mask.copy()

    def _result(mask: np.ndarray, count: int) -> MetalDetectionResult:
        polygons = [
            PolygonData(id=index, points=[(1, 1), (5, 1), (5, 5), (1, 5)])
            for index in range(1, count + 1)
        ]
        return MetalDetectionResult(
            accepted=polygons,
            debug_images={"metal_filtered_mask": mask},
        )

    legacy = _result(legacy_mask, 20)
    refined = _result(refined_mask, 21)
    watershed = _result(watershed_mask, 24)

    assert _prefer_contrast_refined_legacy(
        legacy=legacy,
        refined=refined,
        watershed=watershed,
    )
    assert not _prefer_contrast_refined_legacy(
        legacy=legacy,
        refined=_result(refined_mask, 22),
        watershed=watershed,
    )


def test_auto_local_refinement_uses_stable_source_filtered_candidate(monkeypatch) -> None:
    mask = np.full((100, 100), 255, dtype=np.uint8)

    def _result(count: int) -> MetalDetectionResult:
        return MetalDetectionResult(
            accepted=[
                PolygonData(id=index, points=[(1, 1), (5, 1), (5, 5), (1, 5)])
                for index in range(1, count + 1)
            ],
            debug_images={"metal_filtered_mask": mask},
        )

    by_contrast = {12.0: 120, 16.0: 110, 20.0: 105, 24.0: 104}

    def _detect(_gray, candidate_config, **_kwargs):
        return _result(by_contrast[float(candidate_config.min_object_source_contrast)])

    monkeypatch.setattr(
        "contour.vision.metal_recovery.detector._detect_metalization_explicit",
        _detect,
    )
    refined, threshold, counts = _stable_local_refinement(
        np.zeros((100, 100), dtype=np.uint8),
        MetalRecoveryConfig(
            min_object_source_contrast=12.0,
            auto_source_contrast_step=4.0,
        ),
        source_image=None,
        reference=_result(100),
    )

    assert refined is not None
    assert threshold == pytest.approx(20.0)
    assert counts == [120, 110, 105, 104]


def test_directional_gap_bridge_requires_source_intensity_evidence() -> None:
    mask = np.zeros((15, 30), dtype=np.uint8)
    mask[6:9, 3:12] = 255
    mask[6:9, 15:25] = 255
    bright_source = np.zeros_like(mask)
    bright_source[6:9, 12:15] = 80
    dark_source = np.zeros_like(mask)

    bridged = _directionally_bridge_mask(
        mask,
        bright_source,
        bridge_px=3,
        min_source_intensity=45.0,
    )
    rejected = _directionally_bridge_mask(
        mask,
        dark_source,
        bridge_px=3,
        min_source_intensity=45.0,
    )

    assert np.all(bridged[6:9, 12:15] == 255)
    assert np.all(rejected[6:9, 12:15] == 0)


def test_legacy_settings_migration_in_contour_settings() -> None:
    settings = ContourExtractionSettings.from_dict(
        {"metal_sensitivity_0_100": 78, "metal_sensitivity": "low", "metal_segmentation_method": "otsu"}
    )
    assert hasattr(settings, "metal_min_contrast")
    assert settings.metal_segmentation_strategy == "legacy_otsu"


def test_legacy_positive_contrast_bias_migrates_to_minimum_contrast() -> None:
    settings = ContourExtractionSettings.from_dict({"metal_contrast_bias": 25.0})

    config = metal_recovery_config_from_settings(settings)

    assert settings.metal_min_contrast == pytest.approx(25.0)
    assert config.min_contrast == pytest.approx(25.0)


def test_conductor_minimum_contrast_defaults_to_fifty_and_rejects_zero() -> None:
    defaults = ContourExtractionSettings()
    restored = ContourExtractionSettings.from_dict(
        {"metal_min_contrast": 0.0, "metal_auto_contrast_step": -1.0}
    )

    assert defaults.metal_min_contrast == pytest.approx(50.0)
    assert defaults.metal_auto_contrast_step == pytest.approx(10.0)
    assert defaults.metal_auto_source_contrast_step == pytest.approx(4.0)
    assert defaults.metal_auto_directional_gap_bridge_px == 3
    assert defaults.metal_auto_directional_gap_min_source_intensity == pytest.approx(45.0)
    assert standard_metal_preset_payload()["metal_min_contrast"] == pytest.approx(50.0)
    assert noisy_sem_metal_preset_payload()["metal_min_contrast"] == pytest.approx(50.0)
    assert restored.metal_min_contrast == pytest.approx(1.0)
    assert restored.metal_auto_contrast_step == pytest.approx(0.0)
    assert metal_recovery_config_from_settings(restored).min_contrast == pytest.approx(1.0)
    assert metal_recovery_config_from_settings(restored).auto_contrast_step == pytest.approx(0.0)


def test_watershed_settings_roundtrip_into_recovery_config() -> None:
    settings = ContourExtractionSettings.from_dict(
        {
            "metal_watershed_smoothing_sigma": 2.5,
            "metal_watershed_core_margin": 12.0,
            "metal_watershed_groove_margin": 20.0,
            "metal_watershed_rim_probe_px": 9,
            "metal_watershed_seed_speckle_px": 0,
        }
    )
    config = metal_recovery_config_from_settings(settings)

    assert settings.metal_watershed_smoothing_sigma == pytest.approx(2.5)
    assert config.watershed_smoothing_sigma == pytest.approx(2.5)
    assert config.watershed_core_margin == pytest.approx(12.0)
    assert config.watershed_groove_margin == pytest.approx(20.0)
    assert config.watershed_rim_probe_px == 9
    assert config.watershed_seed_speckle_px == 0


def test_adaptive_threshold_settings_roundtrip_into_recovery_config() -> None:
    settings = ContourExtractionSettings.from_dict(
        {
            "metal_segmentation_strategy": "local_adaptive",
            "metal_adaptive_block_size": 31,
            "metal_adaptive_c": 2.5,
            "metal_adaptive_method": "mean",
        }
    )
    config = metal_recovery_config_from_settings(settings)

    assert settings.metal_segmentation_strategy == "local_adaptive"
    assert settings.metal_adaptive_block_size == 31
    assert settings.metal_adaptive_c == pytest.approx(2.5)
    assert settings.metal_adaptive_method == "mean"
    assert config.segmentation_strategy == "local_adaptive"
    assert config.adaptive_block_size == 31
    assert config.adaptive_c == pytest.approx(2.5)
    assert config.adaptive_method == "mean"


def test_watershed_parameter_change_invalidates_raw_segmentation_cache() -> None:
    from contour.vision.metal_recovery.pipeline_stages import (
        _SEGMENTATION_CACHE,
        clear_metal_segmentation_cache,
    )

    clear_metal_segmentation_cache()
    img = _noisy_sem_synthetic()
    build_metal_extraction_mask(
        img,
        MetalRecoveryConfig(use_wide_conductor_gradient=True, watershed_core_margin=8.0),
    )
    sig = next(iter(_SEGMENTATION_CACHE))
    entry = _SEGMENTATION_CACHE[sig]
    build_metal_extraction_mask(
        img,
        MetalRecoveryConfig(use_wide_conductor_gradient=True, watershed_core_margin=16.0),
    )
    assert entry.watershed_key is not None
    assert entry.watershed_key[1] == 16.0
