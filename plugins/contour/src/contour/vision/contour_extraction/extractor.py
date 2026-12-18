"""High-level SEM contour extraction pipeline.

This module is intentionally independent from the legacy ``contour_extractor``:
it receives a grayscale/BGR image, builds a filled foreground mask, extracts a
hierarchy with ``RETR_TREE``, filters vector components, and finally exposes
geometry as polygons or boxes through the shared ``vision.schemas`` dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..._native import backend
from ..io_normalize import make_image_ref, to_gray_u8
from ..preprocessing import NoiseLevel, PreprocessConfig
from ..schemas import (
    AppMode,
    ContourExtractionOutput,
    HierarchicalComponent,
    ImageRef,
    OutputShapeKind,
    RotatedBox,
    SemPolarity,
)
from .hierarchy import build_hierarchy_from_mask
from .sem_filled_mask import FilledMaskResult, FilledMaskSegmentationConfig, extract_filled_mask

SEM_BACKEND_LEGACY = "legacy"
SEM_BACKEND_AUTO = "sem"


@dataclass(frozen=True, slots=True)
class SemContourConfig:
    """Internal config generated from presets or a legacy UI settings object."""

    output_kind: OutputShapeKind = OutputShapeKind.POLYGON
    noise_level: NoiseLevel = NoiseLevel.MEDIUM
    polarity: SemPolarity = SemPolarity.AUTO
    segmentation: FilledMaskSegmentationConfig = field(default_factory=FilledMaskSegmentationConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    hierarchy_epsilon: float = 1.2
    preserve_hierarchy: bool = True
    min_area: float = 10.0
    max_area: float | None = None
    min_perimeter: float = 0.0
    max_perimeter: float | None = None
    min_bbox_width: int = 0
    max_bbox_width: int | None = None
    min_bbox_height: int = 0
    max_bbox_height: int | None = None
    min_aspect_ratio: float = 0.0
    max_aspect_ratio: float | None = None
    exclude_border_touching: bool = False
    min_hierarchy_depth: int = 0
    max_hierarchy_depth: int | None = None
    min_inner_hole_area: float = 100.0
    max_hole_area_ratio: float | None = None
    box_from_holes: bool = False
    min_polygon_width_px: float = 0.0

    @classmethod
    def from_legacy_settings(cls, settings: Any) -> SemContourConfig:
        output_kind = _output_kind_from_text(getattr(settings, "output_mode", "polygon"))
        noise_level = _noise_from_text(getattr(settings, "sem_noise_level", "medium"))
        polarity = _polarity_from_text(getattr(settings, "sem_polarity", "auto"))
        min_area = float(getattr(settings, "min_area", 10.0))
        segmentation = FilledMaskSegmentationConfig(
            min_component_area=max(1, round(min_area * 0.5)),
            close_radius=2 if noise_level != NoiseLevel.HIGH else 1,
            max_hole_fill_area=80 if bool(getattr(settings, "max_hole_area_ratio", None)) else 200,
        )
        preprocess = PreprocessConfig(denoise=noise_level)
        return cls(
            output_kind=output_kind,
            noise_level=noise_level,
            polarity=polarity,
            segmentation=segmentation,
            preprocess=preprocess,
            hierarchy_epsilon=float(getattr(settings, "epsilon", 1.2) or 1.2),
            preserve_hierarchy=bool(getattr(settings, "sem_preserve_hierarchy", True)),
            min_area=min_area,
            max_area=_none_if_zero(getattr(settings, "max_area", None), float),
            min_perimeter=float(getattr(settings, "min_perimeter", 0.0) or 0.0),
            max_perimeter=_none_if_zero(getattr(settings, "max_perimeter", None), float),
            min_bbox_width=max(0, int(getattr(settings, "min_bbox_width", 0) or 0)),
            max_bbox_width=_none_if_zero(getattr(settings, "max_bbox_width", None), int),
            min_bbox_height=max(0, int(getattr(settings, "min_bbox_height", 0) or 0)),
            max_bbox_height=_none_if_zero(getattr(settings, "max_bbox_height", None), int),
            min_aspect_ratio=max(0.0, float(getattr(settings, "min_aspect_ratio", 0.0) or 0.0)),
            max_aspect_ratio=_none_if_zero(getattr(settings, "max_aspect_ratio", None), float),
            exclude_border_touching=bool(getattr(settings, "exclude_border_touching", False)),
            min_hierarchy_depth=max(0, int(getattr(settings, "min_hierarchy_depth", 0) or 0)),
            max_hierarchy_depth=_none_if_zero(getattr(settings, "max_hierarchy_depth", None), int),
            min_inner_hole_area=max(0.0, float(getattr(settings, "min_inner_hole_area", 100.0) or 100.0)),
            max_hole_area_ratio=_none_if_zero(getattr(settings, "max_hole_area_ratio", None), float),
            min_polygon_width_px=max(0.0, float(getattr(settings, "min_polygon_width_px", 0.0) or 0.0)),
        )


@dataclass(slots=True)
class SemContourExtractor:
    """Filled-mask contour extraction for noisy SEM topology."""

    config: SemContourConfig

    def extract(self, image: Any, *, image_path: str | None = None) -> ContourExtractionOutput:
        gray = to_gray_u8(image)
        image_ref: ImageRef = make_image_ref(image_path, gray)
        seg = extract_filled_mask(
            gray,
            config=self.config.segmentation,
            preprocess=self.config.preprocess,
            polarity=self.config.polarity,
        )
        _contours, components = build_hierarchy_from_mask(seg.mask, epsilon=max(0.0, self.config.hierarchy_epsilon))
        components = self._filter_components(components, gray.shape, seg)
        if self.config.output_kind is OutputShapeKind.AXIS_ALIGNED_BOX:
            components = [self._component_as_box(c) for c in components if self.config.box_from_holes or not c.is_hole]
        elif self.config.output_kind is OutputShapeKind.ROTATED_BOX:
            components = [
                self._component_as_rotated_box(c) for c in components if self.config.box_from_holes or not c.is_hole
            ]
        components = self._remap_parent_ids(components)
        return ContourExtractionOutput(
            image=image_ref,
            mode=AppMode.CONTOUR,
            output_kind=self.config.output_kind,
            filled_mask=seg.mask,
            components=components,
            strategy_used=str(seg.strategy),
            quality_notes=[
                f"polarity={seg.polarity}",
                "alternatives=" + ", ".join(f"{name}:{score:.2f}" for name, score in seg.alternatives[:4]),
            ],
            debug={
                "preprocessed": seg.preprocessed,
                "alternatives": list(seg.alternatives),
            },
        )

    def _filter_components(
        self,
        components: list[HierarchicalComponent],
        image_shape: tuple[int, ...],
        seg: FilledMaskResult,
    ) -> list[HierarchicalComponent]:
        return backend.sem_select(components, image_shape[:2], self.config, seg.mask)

    @staticmethod
    def _component_as_box(component: HierarchicalComponent) -> HierarchicalComponent:
        return backend.sem_box(component, False, RotatedBox)

    @staticmethod
    def _component_as_rotated_box(component: HierarchicalComponent) -> HierarchicalComponent:
        return backend.sem_box(component, True, RotatedBox)

    @staticmethod
    def _remap_parent_ids(components: list[HierarchicalComponent]) -> list[HierarchicalComponent]:
        return backend.sem_remap(components)


def _output_kind_from_text(value: Any) -> OutputShapeKind:
    text = str(value or "").strip().lower()
    if text in {"box", "axis_aligned_box", "axis-aligned-box"}:
        return OutputShapeKind.AXIS_ALIGNED_BOX
    if text in {"rbox", "rotated_box", "rotated-box"}:
        return OutputShapeKind.ROTATED_BOX
    return OutputShapeKind.POLYGON


def _noise_from_text(value: Any) -> NoiseLevel:
    text = str(value or "").strip().lower()
    if text in {NoiseLevel.LOW, NoiseLevel.MEDIUM, NoiseLevel.HIGH}:
        return NoiseLevel(text)
    return NoiseLevel.MEDIUM


def _polarity_from_text(value: Any) -> SemPolarity:
    text = str(value or "").strip().lower()
    if text in {SemPolarity.DARK_FOREGROUND, "dark", "dark_foreground"}:
        return SemPolarity.DARK_FOREGROUND
    if text in {SemPolarity.BRIGHT_FOREGROUND, "bright", "bright_foreground"}:
        return SemPolarity.BRIGHT_FOREGROUND
    return SemPolarity.AUTO


def _none_if_zero(value: Any, caster: type[float] | type[int]) -> Any | None:
    if value in (None, "", 0, 0.0):
        return None
    parsed = caster(value)
    return None if parsed == 0 else parsed


def _perimeter(points: list[tuple[float, float]]) -> float:
    return backend.sem_perimeter(points)


def _box_points(x_coord: int, y_coord: int, width: int, height: int) -> list[tuple[float, float]]:
    left = float(x_coord)
    top = float(y_coord)
    right = float(x_coord + max(1, width))
    bottom = float(y_coord + max(1, height))
    return [(left, top), (right, top), (right, bottom), (left, bottom)]
