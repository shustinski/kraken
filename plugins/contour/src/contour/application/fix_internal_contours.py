from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath

from contour._native import backend

from ..domain import PolygonData
from ..serializers import (
    _cif_paint_mask_from_ring,
)


@dataclass(frozen=True, slots=True)
class InternalContourFamilyIssue:
    outer_id: int
    hole_ids: tuple[int, ...]
    hole_centers_filled: int


@dataclass(frozen=True, slots=True)
class InternalContourAnalysis:
    issues: tuple[InternalContourFamilyIssue, ...] = field(default_factory=tuple)
    checked_families: int = 0
    skipped_klayout_keyholes: int = 0

    @property
    def needs_fix(self) -> bool:
        return bool(self.issues)


@dataclass(frozen=True, slots=True)
class InternalContourFixStats:
    checked_cif_files: int = 0
    checked_families: int = 0
    fixed_cif_files: int = 0
    fixed_families: int = 0
    fixed_hole_regions: int = 0
    skipped_klayout_keyholes: int = 0
    unchanged_cif_files: int = 0
    failed: tuple[str, ...] = field(default_factory=tuple)
    cancelled: bool = False


def _hole_center(point_bbox: tuple[int, int, int, int]) -> tuple[int, int]:
    return backend.hole_center(point_bbox)


def _mask_sample(mask: np.ndarray, left: int, top: int, x_coord: int, y_coord: int) -> int:
    return int(backend.mask_sample(mask, (left, top), (x_coord, y_coord)))


def _rasterize_winding_path_to_mask(path: QPainterPath, image_size: tuple[int, int]) -> np.ndarray:
    image_width, image_height = int(image_size[0]), int(image_size[1])
    image = QImage(image_width, image_height, QImage.Format.Format_Grayscale8)
    image.fill(0)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        fill_path = QPainterPath(path)
        fill_path.setFillRule(Qt.FillRule.WindingFill)
        painter.fillPath(fill_path, QBrush(QColor(255, 255, 255)))
    finally:
        painter.end()
    bytes_per_line = int(image.bytesPerLine())
    return (
        np.asarray(image.constBits().asarray(image.sizeInBytes()), dtype=np.uint8)
        .reshape((image_height, bytes_per_line))[:, :image_width]
        .copy()
    )


def _legacy_cutout_path_for_family(outer: PolygonData, holes: list[PolygonData]) -> QPainterPath:
    from ..graphics_items import _cutout_path_for_polygon, _display_path_for_polygon

    path = QPainterPath()
    path.addPath(_display_path_for_polygon(outer))
    for hole in holes:
        path.addPath(_cutout_path_for_polygon(hole, outer=outer))
    path.setFillRule(Qt.FillRule.WindingFill)
    return path


def _authored_paint_path_for_outer(outer: PolygonData) -> QPainterPath:
    path = QPainterPath()
    ring = outer.cif_paint_ring
    if len(ring) < 3:
        return path
    first_x, first_y = ring[0]
    path.moveTo(float(first_x), float(first_y))
    for x_coord, y_coord in ring[1:]:
        path.lineTo(float(x_coord), float(y_coord))
    path.closeSubpath()
    path.setFillRule(Qt.FillRule.WindingFill)
    return path


def _is_klayout_keyhole_slot(
    outer: PolygonData,
    holes: list[PolygonData],
    *,
    authored_ring: list[tuple[float, float]] | None = None,
) -> bool:
    ring = authored_ring if authored_ring is not None else outer.cif_paint_ring
    return backend.keyhole_slot(ring, holes, _cif_paint_mask_from_ring)


def analyze_internal_contour_display(
    polygons: list[PolygonData],
    image_size: tuple[int, int],
) -> InternalContourAnalysis:
    def render_family(outer: PolygonData, holes: list[PolygonData]) -> tuple[np.ndarray, np.ndarray]:
        return (
            _rasterize_winding_path_to_mask(_legacy_cutout_path_for_family(outer, holes), image_size),
            _rasterize_winding_path_to_mask(_authored_paint_path_for_outer(outer), image_size),
        )

    issues, checked, skipped = backend.analyze_families(polygons, _cif_paint_mask_from_ring, render_family)
    return InternalContourAnalysis(
        issues=tuple(InternalContourFamilyIssue(outer, tuple(holes), count) for outer, holes, count in issues),
        checked_families=checked,
        skipped_klayout_keyholes=skipped,
    )


def fix_internal_contour_display(
    polygons: list[PolygonData],
    image_size: tuple[int, int],
) -> tuple[list[PolygonData], InternalContourAnalysis, bool]:
    analysis = analyze_internal_contour_display(polygons, image_size)
    if not analysis.needs_fix:
        return polygons, analysis, False
    fixed, changed = backend.apply_family_fixes(polygons, [issue.outer_id for issue in analysis.issues])
    return fixed, analysis, changed


def should_use_cutout_display_for_keyhole_family(
    authored_ring: list[tuple[float, float]],
    outer_points: list[tuple[float, float]],
    hole_rings: list[list[tuple[float, float]]],
    image_size: tuple[int, int],
) -> bool:
    """Return whether CIF load should store cutout-friendly paint rings.

    Non-KLayout keyhole families use cutout display immediately so bridge/cut
    lines stay hidden without rasterizing paint-vs-cutout masks on every load.
    """

    del image_size
    if not hole_rings:
        return False
    outer_area, outer_perimeter, outer_bbox = _metrics_for_ring(outer_points)
    outer = PolygonData(
        id=1,
        points=outer_points,
        is_hole=False,
        parent_id=None,
        category="conductor",
        shape_hint="polygon",
        area=outer_area,
        perimeter=outer_perimeter,
        bbox=outer_bbox,
        cif_paint_ring=[(float(x_coord), float(y_coord)) for x_coord, y_coord in authored_ring],
    )
    holes: list[PolygonData] = []
    for index, hole_points in enumerate(hole_rings, start=2):
        hole_area, hole_perimeter, hole_bbox = _metrics_for_ring(hole_points)
        holes.append(
            PolygonData(
                id=index,
                points=hole_points,
                is_hole=True,
                parent_id=1,
                category="conductor",
                shape_hint="polygon",
                area=hole_area,
                perimeter=hole_perimeter,
                bbox=hole_bbox,
            )
        )
    return not _is_klayout_keyhole_slot(outer, holes, authored_ring=[(float(x), float(y)) for x, y in authored_ring])


def _metrics_for_ring(points: list[tuple[float, float]]) -> tuple[float, float, tuple[int, int, int, int]]:
    from ..domain import compute_polygon_metrics

    return compute_polygon_metrics(points)
