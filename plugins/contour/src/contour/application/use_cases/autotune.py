from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._native import backend
from ...domain import PolygonData
from ...pipeline import PreprocessingPipeline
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
    return backend.tune_run(source_image, reference_polygons)


def _build_reference_stats(image: np.ndarray, target_mask: np.ndarray) -> dict[str, Any]:
    return backend.reference_stats(image, target_mask)


def _build_pipeline_candidates(image_shape: tuple[int, ...], stats: dict[str, Any]) -> list[dict[str, Any]]:
    preferred_threshold_type = "binary" if stats["object_is_brighter"] else "binary_inv"
    fallback_threshold_type = "binary_inv" if preferred_threshold_type == "binary" else "binary"
    threshold_types = [preferred_threshold_type, fallback_threshold_type]
    scales = [1.0, 1.5, 2.0]

    min_component_area, min_component_perimeter = backend.tune_limits(stats)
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

    edge_filters = [
        [],
        [_step("gaussian_blur", kernel_size=3, sigma_x=0.0)],
        [_step("bilateral_filter", diameter=7, sigma_color=60.0, sigma_space=60.0)],
        [_step("sharpen", amount=1.2, sigma=1.0)],
    ]
    color_post = []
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
    color_candidates = [
        [_step("color_binarize", delta=delta, selected_colors=stats["selected_colors"]), *post]
        for delta in stats["color_deltas"]
        for post in color_post
    ]
    return backend.tune_expand_candidates(
        {
            "filters": filter_candidates,
            "binarizers": region_binarizers,
            "post": postprocess_candidates,
            "edge_filters": edge_filters,
            "edges": edge_candidates,
            "colors": color_candidates,
        },
        scales,
    )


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
    return backend.tune_contour_candidates(reference_polygons, image_shape)


def _scaled_steps(scale: float, steps: list) -> list:
    return backend.tune_scaled_steps(scale, steps)


def _pipeline_signature(config: dict[str, Any]) -> str:
    return json.dumps(config, ensure_ascii=False, sort_keys=True)


def _infer_object_type(reference_polygons: list[PolygonData]) -> str:
    return backend.tune_object_type(reference_polygons)


def _reference_touches_border(reference_polygons: list[PolygonData], image_shape: tuple[int, ...]) -> bool:
    return backend.tune_border(reference_polygons, image_shape)


def _reference_roi_bbox(
    reference_polygons: list[PolygonData], image_shape: tuple[int, ...]
) -> tuple[int, int, int, int]:
    return backend.tune_roi(reference_polygons, image_shape)


def _crop_image(image: np.ndarray, roi_bbox: tuple[int, int, int, int]) -> np.ndarray:
    return backend.tune_crop(image, roi_bbox)


def _shift_polygons(polygons: list[PolygonData], dx: int, dy: int) -> list[PolygonData]:
    return backend.tune_shift(polygons, dx, dy)


def _render_polygon_mask(image_shape: tuple[int, ...], polygons: list[PolygonData]) -> np.ndarray:
    return backend.tune_render(image_shape[:2], polygons)


def _candidate_block_sizes(image_shape: tuple[int, ...]) -> list[int]:
    return backend.tune_blocks(image_shape)


def _step(operation_name: str, **parameters: Any):
    step = PreprocessingPipeline.create_step(operation_name)
    step.parameters.update(parameters)
    return step
