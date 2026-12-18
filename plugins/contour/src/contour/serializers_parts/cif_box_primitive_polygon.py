"""serializers: cif box primitive polygon."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from contour.domain import PolygonData
from contour.i18n import tr

from ..infrastructure.cif_primitives import CifBox, CifPrimitive


def _cif_box_primitive_to_polygon(
    box: CifBox,
    image_size: tuple[int, int],
    polygon_id: int,
) -> PolygonData:
    from contour.serializers_parts.cif_box_polygon import _single_cif_record

    polygon = _single_cif_record(box, image_size, polygon_id)
    if polygon is None:
        raise ValueError("Missing CIF box")
    return polygon


def _cif_primitives_to_polygons(
    cif_path: Path,
    primitives: Iterable[CifPrimitive],
) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]]:
    from contour._native import backend

    return backend.cif_records(primitives, PolygonData, tr("cif_size_header_missing", path=cif_path))
