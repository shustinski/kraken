from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._native import backend
from ...domain import PolygonData, integer_points
from ...pipeline import PreprocessingPipeline
from ...utils import ensure_uint8
from ..processing import ContourExtractionSettings


@dataclass(frozen=True, slots=True)
class AutoTuneResult:
    pipeline_config: dict[str, Any]
    contour_settings: ContourExtractionSettings
    score: float
    mask_score: float
    roi_bbox: tuple[int, int, int, int]
    evaluations: int


def auto_tune_pipeline(
    source_image: Any,
    reference_polygons: list[PolygonData],
) -> AutoTuneResult:
    image = ensure_uint8(np.asarray(source_image))
    if image.ndim not in (2, 3):
        raise ValueError("Auto tune expects a grayscale-compatible image.")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Auto tune expects a grayscale-compatible image.")
    if not reference_polygons:
        raise ValueError("Auto tune requires at least one reference polygon.")

    roi_bbox = _reference_roi_bbox(reference_polygons, image.shape)
    crop = _crop_image(image, roi_bbox)
    local_reference_polygons = _shift_polygons(reference_polygons, -roi_bbox[0], -roi_bbox[1])
    target_mask = _render_polygon_mask(crop.shape, local_reference_polygons)
    if not np.any(target_mask):
        raise ValueError("Reference polygons do not cover any pixels.")

    stats = _build_reference_stats(crop, target_mask)
    pipeline_candidates = _build_pipeline_candidates(crop.shape, stats)
    best_mask_candidates, mask_evaluations = _rank_mask_candidates(crop, target_mask, pipeline_candidates)
    contour_candidates = _build_contour_candidates(local_reference_polygons, crop.shape)

    reference_count = sum(not polygon.is_hole for polygon in local_reference_polygons)
    pipeline, settings, score, mask_score, evaluations = backend.tune_contours(
        target_mask, best_mask_candidates, contour_candidates, reference_count
    )
    return AutoTuneResult(
        pipeline_config=dict(pipeline),
        contour_settings=ContourExtractionSettings.from_dict(settings.to_dict()),
        score=score,
        mask_score=mask_score,
        roi_bbox=roi_bbox,
        evaluations=mask_evaluations + evaluations,
    )


def _build_reference_stats(image: np.ndarray, target_mask: np.ndarray) -> dict[str, Any]:
    return backend.reference_stats(image, target_mask)


def _build_pipeline_candidates(image_shape: tuple[int, ...], stats: dict[str, Any]) -> list[dict[str, Any]]:
    preferred_threshold_type = "binary" if stats["object_is_brighter"] else "binary_inv"
    fallback_threshold_type = "binary_inv" if preferred_threshold_type == "binary" else "binary"
    threshold_types = [preferred_threshold_type, fallback_threshold_type]
    scales = [1.0, 1.5, 2.0]

    min_component_area = max(1.0, min(stats["component_areas"], default=0.0) * 0.35)
    min_component_perimeter = max(1.0, min(stats["component_perimeters"], default=0.0) * 0.4)
    block_sizes = _candidate_block_sizes(image_shape)

    filter_candidates = [
        [],
        [_step("clahe", clip_limit=2.0, tile_grid_size=8)],
        [_step("gaussian_blur", kernel_size=3, sigma_x=0.0)],
        [_step("gaussian_blur", kernel_size=5, sigma_x=0.0)],
        [_step("median_blur", kernel_size=3)],
        [_step("bilateral_filter", diameter=7, sigma_color=60.0, sigma_space=60.0)],
        [_step("clahe", clip_limit=2.0, tile_grid_size=8), _step("gaussian_blur", kernel_size=3, sigma_x=0.0)],
        [_step("sharpen", amount=1.2, sigma=1.0)],
    ]

    postprocess_candidates = [
        [],
        [_step("morph_open", kernel_size=3, iterations=1, shape="ellipse")],
        [_step("morph_close", kernel_size=3, iterations=1, shape="ellipse")],
        [_step("binary_fill_holes")],
        [_step("morph_open", kernel_size=3, iterations=1, shape="ellipse"), _step("binary_fill_holes")],
        [_step("morph_close", kernel_size=3, iterations=1, shape="ellipse"), _step("binary_fill_holes")],
        [
            _step("binary_fill_holes"),
            _step("binary_filter_area", min_component_area=min_component_area, max_component_area=0.0),
        ],
        [
            _step("binary_fill_holes"),
            _step(
                "binary_filter_perimeter", min_component_perimeter=min_component_perimeter, max_component_perimeter=0.0
            ),
        ],
    ]
    if stats["component_count"] > 1:
        postprocess_candidates.extend(
            [
                [
                    _step("binary_fill_holes"),
                    _step(
                        "watershed_split",
                        distance_ratio=0.35,
                        min_peak_area=2,
                        kernel_size=3,
                        shape="ellipse",
                        background_iterations=1,
                    ),
                ],
                [
                    _step("morph_close", kernel_size=3, iterations=1, shape="ellipse"),
                    _step("binary_fill_holes"),
                    _step(
                        "watershed_split",
                        distance_ratio=0.3,
                        min_peak_area=2,
                        kernel_size=3,
                        shape="ellipse",
                        background_iterations=1,
                    ),
                ],
            ]
        )

    region_binarizers: list[list] = []
    for threshold_type in threshold_types:
        region_binarizers.append([_step("otsu_threshold", threshold_type=threshold_type)])
        for threshold_value in stats["threshold_values"]:
            region_binarizers.append(
                [_step("threshold", threshold=threshold_value, max_value=255.0, threshold_type=threshold_type)]
            )
    for block_size in block_sizes:
        for c_value in (-4.0, 0.0, 4.0):
            region_binarizers.append(
                [
                    _step(
                        "adaptive_threshold",
                        max_value=255.0,
                        adaptive_method="gaussian",
                        threshold_type=preferred_threshold_type,
                        block_size=block_size,
                        c_value=c_value,
                    )
                ]
            )

    edge_candidates = [
        [
            _step(
                "edge_guided_threshold",
                threshold_mode="otsu",
                threshold_type=preferred_threshold_type,
                edge_detector="canny",
                correction_radius=2,
                threshold1=40.0,
                threshold2=120.0,
                aperture_size=3,
                l2gradient=False,
                fill_holes=True,
            )
        ],
        [
            _step(
                "edge_guided_threshold",
                threshold_mode="adaptive",
                max_value=255.0,
                adaptive_method="gaussian",
                threshold_type=preferred_threshold_type,
                block_size=block_sizes[0],
                c_value=0.0,
                edge_detector="canny",
                correction_radius=2,
                threshold1=40.0,
                threshold2=120.0,
                aperture_size=3,
                l2gradient=False,
                fill_holes=True,
            )
        ],
        [
            _step("canny", threshold1=25.0, threshold2=80.0, aperture_size=3, l2gradient=False),
            _step("dilate", kernel_size=3, iterations=1, shape="ellipse"),
            _step("binary_fill_holes"),
        ],
        [
            _step("canny", threshold1=40.0, threshold2=120.0, aperture_size=3, l2gradient=False),
            _step("morph_close", kernel_size=3, iterations=1, shape="ellipse"),
            _step("binary_fill_holes"),
        ],
        [
            _step("canny", threshold1=60.0, threshold2=160.0, aperture_size=3, l2gradient=True),
            _step("morph_close", kernel_size=5, iterations=1, shape="ellipse"),
            _step("binary_fill_holes"),
        ],
    ]

    unique_candidates: dict[str, dict[str, Any]] = {}

    for scale in scales:
        for filter_steps in filter_candidates:
            for binarizer_steps in region_binarizers:
                for postprocess_steps in postprocess_candidates:
                    steps = _scaled_steps(scale, filter_steps + binarizer_steps + postprocess_steps)
                    config = PreprocessingPipeline(steps).to_dict()
                    unique_candidates.setdefault(_pipeline_signature(config), config)

        edge_filters = [
            [],
            [_step("gaussian_blur", kernel_size=3, sigma_x=0.0)],
            [_step("bilateral_filter", diameter=7, sigma_color=60.0, sigma_space=60.0)],
            [_step("sharpen", amount=1.2, sigma=1.0)],
        ]
        for filter_steps in edge_filters:
            for edge_steps in edge_candidates:
                steps = _scaled_steps(scale, filter_steps + edge_steps)
                config = PreprocessingPipeline(steps).to_dict()
                unique_candidates.setdefault(_pipeline_signature(config), config)

        if stats["selected_colors"] and stats["color_distance"] >= 18.0:
            color_post = [
                [],
                [_step("binary_fill_holes")],
                [
                    _step("binary_fill_holes"),
                    _step("binary_filter_area", min_component_area=min_component_area, max_component_area=0.0),
                ],
            ]
            if stats["component_count"] > 1:
                color_post.append(
                    [
                        _step("binary_fill_holes"),
                        _step(
                            "watershed_split",
                            distance_ratio=0.35,
                            min_peak_area=2,
                            kernel_size=3,
                            shape="ellipse",
                            background_iterations=1,
                        ),
                    ]
                )
            for delta in stats["color_deltas"]:
                for postprocess_steps in color_post:
                    steps = _scaled_steps(
                        scale,
                        [
                            _step("color_binarize", delta=delta, selected_colors=stats["selected_colors"]),
                            *postprocess_steps,
                        ],
                    )
                    config = PreprocessingPipeline(steps).to_dict()
                    unique_candidates.setdefault(_pipeline_signature(config), config)

    return list(unique_candidates.values())


def _rank_mask_candidates(
    crop: np.ndarray,
    target_mask: np.ndarray,
    pipeline_candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    return backend.rank_masks(crop, target_mask, pipeline_candidates, PreprocessingPipeline)


def _build_contour_candidates(
    reference_polygons: list[PolygonData],
    image_shape: tuple[int, ...],
) -> list[ContourExtractionSettings]:
    areas = [polygon.area for polygon in reference_polygons if not polygon.is_hole and polygon.area > 0.0]
    perimeters = [
        polygon.perimeter for polygon in reference_polygons if not polygon.is_hole and polygon.perimeter > 0.0
    ]
    object_type = _infer_object_type(reference_polygons)
    reference_touches_border = _reference_touches_border(reference_polygons, image_shape)

    min_area_candidates = [0.0]
    min_perimeter_candidates = [0.0]
    if areas:
        minimum_area = min(areas)
        min_area_candidates.extend([max(1.0, minimum_area * 0.15), max(1.0, minimum_area * 0.4)])
    if perimeters:
        minimum_perimeter = min(perimeters)
        min_perimeter_candidates.extend([max(1.0, minimum_perimeter * 0.2)])

    retrieval_modes = ["RETR_EXTERNAL", "RETR_CCOMP"]
    if any(polygon.is_hole for polygon in reference_polygons):
        retrieval_modes.append("RETR_TREE")

    epsilon_modes = [
        (0.0, False),
        (0.75, False),
        (1.5, False),
        (2.5, False),
        (0.0015, True),
        (0.003, True),
    ]

    unique_candidates: dict[str, ContourExtractionSettings] = {}
    for retrieval_mode in retrieval_modes:
        for approximation_mode in ("CHAIN_APPROX_SIMPLE", "CHAIN_APPROX_NONE"):
            for epsilon, epsilon_relative in epsilon_modes:
                for min_area in min_area_candidates:
                    for min_perimeter in min_perimeter_candidates:
                        candidate = ContourExtractionSettings(
                            retrieval_mode=retrieval_mode,
                            approximation_mode=approximation_mode,
                            epsilon=epsilon,
                            epsilon_relative=epsilon_relative,
                            preserve_corners=True,
                            min_area=min_area,
                            max_area=None,
                            min_perimeter=min_perimeter,
                            min_points=3,
                            object_type=object_type,
                            output_mode="box" if object_type == "via" else "polygon",
                            exclude_border_touching=not reference_touches_border,
                        )
                        signature = json.dumps(candidate.to_dict(), ensure_ascii=False, sort_keys=True)
                        unique_candidates.setdefault(signature, candidate)
    return list(unique_candidates.values())


def _scaled_steps(scale: float, steps: list) -> list:
    result = []
    if abs(scale - 1.0) > 1e-6:
        result.append(_step("scale_resize", scale=scale, interpolation="linear"))
    result.extend(step.clone() for step in steps)
    if abs(scale - 1.0) > 1e-6:
        result.append(_step("scale_resize", scale=(1.0 / scale), interpolation="nearest"))
    return result


def _pipeline_signature(config: dict[str, Any]) -> str:
    return json.dumps(config, ensure_ascii=False, sort_keys=True)


def _infer_object_type(reference_polygons: list[PolygonData]) -> str:
    via_votes = sum(1 for polygon in reference_polygons if polygon.category == "via" or polygon.shape_hint == "box")
    return "via" if via_votes > len(reference_polygons) / 2.0 else "conductor"


def _reference_touches_border(reference_polygons: list[PolygonData], image_shape: tuple[int, ...]) -> bool:
    height, width = image_shape[:2]
    for polygon in reference_polygons:
        x_coord, y_coord, box_width, box_height = polygon.bbox
        if x_coord <= 0 or y_coord <= 0 or x_coord + box_width >= width or y_coord + box_height >= height:
            return True
    return False


def _reference_roi_bbox(
    reference_polygons: list[PolygonData], image_shape: tuple[int, ...]
) -> tuple[int, int, int, int]:
    x_min = min(polygon.bbox[0] for polygon in reference_polygons)
    y_min = min(polygon.bbox[1] for polygon in reference_polygons)
    x_max = max(polygon.bbox[0] + polygon.bbox[2] for polygon in reference_polygons)
    y_max = max(polygon.bbox[1] + polygon.bbox[3] for polygon in reference_polygons)

    padding_x = max(12, round((x_max - x_min) * 0.18))
    padding_y = max(12, round((y_max - y_min) * 0.18))
    height, width = image_shape[:2]

    left = max(0, x_min - padding_x)
    top = max(0, y_min - padding_y)
    right = min(width, x_max + padding_x)
    bottom = min(height, y_max + padding_y)
    return left, top, max(1, right - left), max(1, bottom - top)


def _crop_image(image: np.ndarray, roi_bbox: tuple[int, int, int, int]) -> np.ndarray:
    x_coord, y_coord, width, height = roi_bbox
    return image[y_coord : y_coord + height, x_coord : x_coord + width].copy()


def _shift_polygons(polygons: list[PolygonData], dx: int, dy: int) -> list[PolygonData]:
    shifted: list[PolygonData] = []
    for polygon in polygons:
        clone = polygon.clone()
        clone.points = integer_points([(x_coord + dx, y_coord + dy) for x_coord, y_coord in clone.points])
        bbox_x, bbox_y, bbox_width, bbox_height = clone.bbox
        clone.bbox = (bbox_x + dx, bbox_y + dy, bbox_width, bbox_height)
        shifted.append(clone)
    return shifted


def _render_polygon_mask(image_shape: tuple[int, ...], polygons: list[PolygonData]) -> np.ndarray:
    return backend.tune_render(image_shape[:2], polygons)


def _candidate_block_sizes(image_shape: tuple[int, ...]) -> list[int]:
    min_dimension = max(3, min(image_shape[:2]))
    max_block_size = min_dimension if min_dimension % 2 == 1 else min_dimension - 1
    preferred = [11, 21, 31]
    valid = [size for size in preferred if 3 <= size <= max_block_size]
    return valid or [max(3, max_block_size)]


def _step(operation_name: str, **parameters: Any):
    step = PreprocessingPipeline.create_step(operation_name)
    step.parameters.update(parameters)
    return step
