"""serializers: cif paint mask ring."""

from __future__ import annotations

import os

import numpy as np

from contour._native import backend
from contour.domain import PolygonData, integer_points

from ..domain.polygon_ring import collapse_redundant_polyline_vertices


def _remove_out_and_back_spikes(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return backend.cif_spikes(points)


def _collapse_recovered_outline(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Drop leftover keyhole bridges, out-and-back spikes, and collinear stubs."""

    return backend.pp_recovered(ring)


def _cif_paint_mask_from_ring(
    ring: list[tuple[float, float]],
) -> tuple[np.ndarray, int, int]:
    """Rasterize a CIF ``P`` ring with Qt WindingFill (KLayout viewer semantics)."""

    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath

    local, (left, top, width, height) = backend.winding_path(ring)
    if not local:
        return np.zeros((1, 1), dtype=np.uint8), 0, 0
    path = QPainterPath()
    path.moveTo(*local[0])
    for point in local[1:]:
        path.lineTo(*point)
    path.closeSubpath()
    path.setFillRule(Qt.FillRule.WindingFill)
    image = QImage(width, height, QImage.Format.Format_Grayscale8)
    image.fill(0)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillPath(path, QBrush(QColor(255, 255, 255)))
    finally:
        painter.end()
    mask = (
        np.asarray(
            image.constBits().asarray(image.sizeInBytes()),
            dtype=np.uint8,
        )
        .reshape((height, image.bytesPerLine()))[:, :width]
        .copy()
    )
    return mask, left, top


def _stamp_cif_paint_ring_on_mask(
    mask: np.ndarray,
    ring: list[tuple[float, float]],
    origin: tuple[int, int],
    *,
    value: int = 255,
) -> None:
    """Paint a CIF ring into ``mask`` using Qt WindingFill (KLayout viewer semantics)."""

    paint_mask, left, top = _cif_paint_mask_from_ring(ring)
    backend.stamp_winding(mask, paint_mask, (left - int(origin[0]), top - int(origin[1])), int(value))


def _polygon_uses_authored_cif_paint_ring(polygon: PolygonData) -> bool:
    """True when display must use the authored CIF ring with WindingFill (keyhole split)."""

    return backend.uses_authored_ring(polygon)


def _ensure_cif_paint_rings(polygons: list[PolygonData]) -> None:
    """No-op; authored rings are attached during keyhole recovery only."""

    del polygons


def _render_cif_klayout_layer_mask(
    image_size: tuple[int, int],
    polygons: list[PolygonData],
) -> np.ndarray:
    """Rasterize loaded polygons the way KLayout paints independent CIF ``P`` commands."""

    return backend.winding_layer(image_size, polygons, _cif_paint_mask_from_ring)


def _legacy_cut_hole_recovery_enabled() -> bool:
    return str(os.environ.get("CONTOUR_CIF_RECOVER_LEGACY_CUT_HOLES", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _nested_outer_punch_on_load_enabled() -> bool:
    """Opt-in only: punch nested outers after CIF load.

    Default is off so filled coverage matches KLayout / CIF semantics (each ``P``
    is painted independently; overlaps OR together; no cross-polygon subtraction).
    Enable via ``CONTOUR_CIF_PUNCH_NESTED_OUTERS`` when an empty window under a
    nested island is required for editing.
    """

    return str(os.environ.get("CONTOUR_CIF_PUNCH_NESTED_OUTERS", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _ring_coords_from_shapely(coords) -> list[tuple[float, float]]:
    points = [(float(x_coord), float(y_coord)) for x_coord, y_coord in list(coords)[:-1]]
    points = integer_points(points)
    collapsed = collapse_redundant_polyline_vertices(points, closed=True, min_vertices=3)
    return collapsed if len(collapsed) >= 3 else points
