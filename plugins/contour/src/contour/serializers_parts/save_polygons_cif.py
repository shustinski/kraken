"""serializers: save polygons cif."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from uuid import uuid4

from contour._native import backend
from contour.domain import PolygonData
from contour.serializers_parts.cv_object_polygon import (
    _cv_coord,
    _note_cif_phase_timing,
    _note_cif_slit_target,
    invalidate_cif_parse_cache,
)
from contour.serializers_parts.module_state import _BOUNDARY_SNAP_NEIGHBOR_WINDOW, CIF_CUTOUT_DISPLAY_MARKER


def save_polygons_cif(
    path: str | Path,
    image_path: str,
    polygons: list[PolygonData],
    image_size: tuple[int, int],
    layer_name: str = "NM",
    *,
    cutout_display: bool = False,
) -> Path:
    output = Path(path)
    width, height = int(image_size[0]), int(image_size[1])
    lines = [
        "DS 1 1 1;",
        f"L {layer_name};",
        f"( R {Path(image_path).name} );",
        f"( S {width} {height} );",
    ]
    if cutout_display:
        lines.append(CIF_CUTOUT_DISPLAY_MARKER)
    body = backend.cif_body(
        polygons, (width, height), _BOUNDARY_SNAP_NEIGHBOR_WINDOW, _note_cif_phase_timing, _note_cif_slit_target
    )
    # Publish only a complete file: a worker terminated mid-write (batch
    # pause) leaves the previous CIF, or none, never a truncated one.
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.part")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
            stream.write(body)
            stream.write("DF;\nE\n")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    invalidate_cif_parse_cache([output])
    return output


def save_polygons_csv(path: str | Path, image_path: str, polygons: list[PolygonData]) -> Path:
    output = Path(path)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_path",
                "polygon_id",
                "vertex_index",
                "x",
                "y",
                "is_hole",
                "parent_id",
                "category",
                "shape_hint",
                "area",
                "perimeter",
                "bbox_x",
                "bbox_y",
                "bbox_width",
                "bbox_height",
            ]
        )
        for polygon in polygons:
            for vertex_index, (x_coord, y_coord) in enumerate(polygon.points):
                writer.writerow(
                    [
                        image_path,
                        polygon.id,
                        vertex_index,
                        str(_cv_coord(x_coord)),
                        str(_cv_coord(y_coord)),
                        int(polygon.is_hole),
                        "" if polygon.parent_id is None else polygon.parent_id,
                        polygon.category,
                        polygon.shape_hint,
                        f"{polygon.area:.6f}",
                        f"{polygon.perimeter:.6f}",
                        polygon.bbox[0],
                        polygon.bbox[1],
                        polygon.bbox[2],
                        polygon.bbox[3],
                    ]
                )
    return output


def save_polygons_txt(path: str | Path, image_path: str, polygons: list[PolygonData]) -> Path:
    output = Path(path)
    lines = [f"image_path: {image_path}", f"polygon_count: {len(polygons)}", ""]
    for polygon in polygons:
        points_repr = ", ".join(f"({_cv_coord(x)}, {_cv_coord(y)})" for x, y in polygon.points)
        lines.extend(
            [
                f"polygon_id: {polygon.id}",
                f"  is_hole: {polygon.is_hole}",
                f"  parent_id: {polygon.parent_id}",
                f"  category: {polygon.category}",
                f"  shape_hint: {polygon.shape_hint}",
                f"  area: {polygon.area:.6f}",
                f"  perimeter: {polygon.perimeter:.6f}",
                f"  bbox: {polygon.bbox}",
                f"  points: [{points_repr}]",
                "",
            ]
        )
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
