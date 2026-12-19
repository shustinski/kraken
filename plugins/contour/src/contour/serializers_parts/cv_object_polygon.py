"""serializers: cv object polygon."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

from contour._native import backend
from contour.domain import PolygonData
from contour.serializers_parts.module_state import (
    _CIF_PARSE_CACHE,
    _CIF_PARSE_CACHE_LOCK,
    _CIF_PARSE_CACHE_MAX_ENTRIES,
)


def _note_cif_phase_timing(phase: str, started_at: float) -> None:
    from ..infrastructure.cif_operation_profiler import note_cif_operation_timing

    note_cif_operation_timing(phase, (perf_counter() - started_at) * 1000.0)


def _note_cif_slit_target(*, neighbor_hole: bool) -> None:
    from ..infrastructure.cif_operation_profiler import note_cif_operation_count

    note_cif_operation_count(
        "cif_hole_neighbor_slit" if neighbor_hole else "cif_hole_outer_slit",
    )


def _path_cache_identity(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(os.fspath(path))))


def clear_cif_parse_cache() -> None:
    with _CIF_PARSE_CACHE_LOCK:
        _CIF_PARSE_CACHE.clear()


def invalidate_cif_parse_cache(paths: Iterable[str | Path]) -> None:
    identities = {_path_cache_identity(path) for path in paths}
    if not identities:
        return
    with _CIF_PARSE_CACHE_LOCK:
        for key in list(_CIF_PARSE_CACHE.keys()):
            if key[0] in identities:
                _CIF_PARSE_CACHE.pop(key, None)


def _cif_parse_cache_key(path: Path) -> tuple[str, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (_path_cache_identity(path), stat.st_mtime_ns, stat.st_size)


def _cache_cif_parse_result(
    cache_key: tuple[str, int, int],
    image_name: str | None,
    image_size: tuple[int, int] | None,
    polygons: list[PolygonData],
) -> None:
    with _CIF_PARSE_CACHE_LOCK:
        if len(_CIF_PARSE_CACHE) >= _CIF_PARSE_CACHE_MAX_ENTRIES:
            _CIF_PARSE_CACHE.pop(next(iter(_CIF_PARSE_CACHE)))
        _CIF_PARSE_CACHE[cache_key] = (
            image_name,
            image_size,
            [polygon.clone() for polygon in polygons],
        )


def save_polygons_json(
    path: str | Path,
    image_path: str,
    polygons: list[PolygonData],
    metadata: dict[str, object] | None = None,
) -> Path:
    output = Path(path)
    payload = {
        "image_path": image_path,
        "polygon_count": len(polygons),
        "polygons": [polygon.to_dict() for polygon in polygons],
        "metadata": metadata or {},
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def _polygon_bbox_values(polygon: PolygonData) -> tuple[float, float, float, float]:
    return backend.polygon_bounds(polygon)


def _cv_coord(value: float) -> int:
    return round(float(value))


def _cv_ring(points: list[tuple[float, float]]) -> list[list[int]]:
    return backend.cv_ring(points)


def _pixel_box_center_and_size(
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> tuple[int, int, int, int]:
    """Encode integer pixel bounds without moving odd-sized boxes."""

    return backend.cv_box((left, top, right, bottom))


def _pixel_box_bounds(center: float, size: float) -> tuple[float, float]:
    """Decode the pixel-bound convention used by CIF/CV box records."""

    return backend.pixel_bounds(center, size)


def _cv_object_from_polygon(polygon: PolygonData, holes: list[PolygonData]) -> dict[str, object]:
    return backend.cv_record(polygon, holes)


def _cv_objects_from_polygons(polygons: list[PolygonData]) -> list[dict[str, object]]:
    return backend.cv_records(polygons)


def _cv_json_array(values: list[object], *, indent: int) -> str:
    if all(isinstance(value, int) for value in values):
        return "[" + ", ".join(str(value) for value in values) + "]"
    if all(isinstance(value, list) and all(isinstance(coord, int) for coord in value) for value in values):
        prefix = " " * indent
        inner_prefix = " " * (indent + 2)
        rows = []
        for start in range(0, len(values), 8):
            chunk = values[start : start + 8]
            rows.append(
                ", ".join(_cv_json_array(value, indent=indent + 2) for value in chunk if isinstance(value, list))
            )
        if len(rows) == 1:
            return "[" + rows[0] + "]"
        tail_rows = [inner_prefix + row for row in rows[1:]]
        return "[" + rows[0] + ",\n" + ",\n".join(tail_rows) + "\n" + prefix + "]"
    return json.dumps(values, ensure_ascii=False, indent=2)


def _cv_json_object(item: dict[str, object], *, indent: int) -> str:
    prefix = " " * indent
    child_prefix = " " * (indent + 2)
    lines = [prefix + "{"]
    entries = list(item.items())
    for index, (key, value) in enumerate(entries):
        suffix = "," if index < len(entries) - 1 else ""
        key_text = json.dumps(str(key), ensure_ascii=False)
        if key == "coordinates" and isinstance(value, list):
            if item.get("type") == "Polygon":
                ring_blocks = [_cv_json_array(ring, indent=indent + 4) for ring in value if isinstance(ring, list)]
                coordinates = (
                    "[\n" + ",\n".join(" " * (indent + 4) + block for block in ring_blocks) + "\n" + child_prefix + "]"
                )
            else:
                coordinates = _cv_json_array(value, indent=indent + 2)
            lines.append(f"{child_prefix}{key_text}: {coordinates}{suffix}")
        elif isinstance(value, list):
            lines.append(f"{child_prefix}{key_text}: {_cv_json_array(value, indent=indent + 2)}{suffix}")
        else:
            lines.append(f"{child_prefix}{key_text}: {json.dumps(value, ensure_ascii=False)}{suffix}")
    lines.append(prefix + "}")
    return "\n".join(lines)
