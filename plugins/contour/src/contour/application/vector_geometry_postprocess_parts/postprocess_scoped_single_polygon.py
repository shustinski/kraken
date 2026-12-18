"""vector_geometry_postprocess: postprocess scoped single polygon."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contour._native import backend as _native
from contour.domain import PolygonData


def _postprocess_scoped_single_polygon(
    target: PolygonData,
    settings: VectorGeometrySettings,
) -> PolygonData | None:
    return _native.pp_scoped(target, settings)


if TYPE_CHECKING:
    from contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon import (
        VectorGeometrySettings,
    )
