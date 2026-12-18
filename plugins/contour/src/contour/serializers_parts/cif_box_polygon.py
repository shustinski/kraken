"""serializers: cif box polygon."""

from __future__ import annotations

import json
from pathlib import Path

from contour.domain import PolygonData
from contour.i18n import tr
from contour.infrastructure.cif_primitives import CifBox, CifComment, CifPolygon, CifPrimitive
from contour.serializers_parts.module_state import CIF_CUTOUT_DISPLAY_MARKER


def load_polygons_cv(path: str | Path) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]]:
    from contour.serializers_parts.cv_point_points import _cv_object_id
    from contour.serializers_parts.polygons_cv_object import _polygons_from_cv_object

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("CV vector file must contain an object")
    image_payload = payload.get("image")
    image_name: str | None = None
    image_size: tuple[int, int] | None = None
    if isinstance(image_payload, dict):
        if image_payload.get("path") is not None:
            image_name = str(image_payload.get("path"))
        raw_size = image_payload.get("size")
        if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2:
            image_size = (int(raw_size[0]), int(raw_size[1]))
    objects = payload.get("objects", [])
    if not isinstance(objects, list):
        raise ValueError("CV vector file objects must be a list")
    polygons: list[PolygonData] = []
    object_items = [item for item in objects if isinstance(item, dict)]
    reserved_ids = {_cv_object_id(item, index + 1) for index, item in enumerate(object_items)}
    next_generated_id = (max(reserved_ids) + 1) if reserved_ids else 1
    for index, item in enumerate(object_items, start=1):
        if not isinstance(item, dict):
            continue
        loaded, next_generated_id = _polygons_from_cv_object(item, index, next_generated_id)
        polygons.extend(loaded)
    return image_name, image_size, polygons


def load_polygons_vector(path: str | Path) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]]:
    from contour.serializers_parts.load_polygons_cif import load_polygons_cif

    vector_path = Path(path)
    if vector_path.suffix.lower() == ".cv":
        return load_polygons_cv(vector_path)
    return load_polygons_cif(vector_path)


def _cif_cutout_display_requested(cif_path: Path, *, text: str | None = None) -> bool:
    if text is None:
        text = _read_cif_text(cif_path)
    return any(line.strip() == CIF_CUTOUT_DISPLAY_MARKER.strip() for line in text.splitlines())


def save_polygons_vector(
    path: str | Path,
    image_path: str,
    polygons: list[PolygonData],
    image_size: tuple[int, int],
    *,
    cutout_display: bool = False,
) -> Path:
    from contour.serializers_parts.cv_point_points import save_polygons_cv
    from contour.serializers_parts.save_polygons_cif import save_polygons_cif

    vector_path = Path(path)
    if vector_path.suffix.lower() == ".cv":
        return save_polygons_cv(vector_path, image_path, polygons, image_size=image_size)
    return save_polygons_cif(
        vector_path,
        image_path,
        polygons,
        image_size=image_size,
        cutout_display=cutout_display,
    )


def _parse_cif_int(value: str) -> int:
    normalized = str(value or "").strip().rstrip(";")
    if not normalized:
        raise ValueError(tr("empty_cif_integer_token"))
    return int(normalized)


def _clone_polygon_with_id(polygon: PolygonData, polygon_id: int) -> PolygonData:
    """Copy polygon fields without re-normalizing already-integer vertex coordinates."""

    return PolygonData(
        id=polygon_id,
        points=list(polygon.points),
        is_hole=polygon.is_hole,
        parent_id=polygon.parent_id,
        category=str(polygon.category),
        shape_hint=str(polygon.shape_hint),
        area=float(polygon.area),
        perimeter=float(polygon.perimeter),
        bbox=(int(polygon.bbox[0]), int(polygon.bbox[1]), int(polygon.bbox[2]), int(polygon.bbox[3])),
        reject_reason=str(polygon.reject_reason),
        cif_paint_ring=list(polygon.cif_paint_ring),
    )


def _extract_parenthesized_tokens(line: str) -> list[str]:
    text = line.strip()
    if "(" not in text or ")" not in text:
        return []
    start = text.index("(") + 1
    end = text.rfind(")")
    if end <= start:
        return []
    return text[start:end].replace(";", " ").split()


def _read_cif_text(path: str | Path) -> str:
    cif_path = Path(path)
    payload = cif_path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1251", "cp866"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("cp1251", errors="replace")


def _single_cif_record(record: CifPrimitive, image_size: tuple[int, int], polygon_id: int) -> PolygonData | None:
    """Compatibility adapter for callers converting one primitive."""
    from contour._native import backend

    header = CifComment(f"( S {image_size[0]} {image_size[1]} )")
    _, _, records = backend.cif_records((header, record), PolygonData, "Missing CIF dimensions")
    if not records:
        return None
    polygon: PolygonData = records[0]
    polygon.id = polygon_id
    return polygon


def _cif_box_to_polygon(
    box_width: int,
    box_height: int,
    center_x: int,
    center_y: int,
    image_size: tuple[int, int],
    polygon_id: int,
) -> PolygonData:
    polygon = _single_cif_record(CifBox(box_width, box_height, center_x, center_y, 1, 0), image_size, polygon_id)
    if polygon is None:
        raise ValueError("Missing CIF box")
    return polygon


def _cif_polygon_points_to_polygon(
    raw_points: list[tuple[int, int]],
    image_size: tuple[int, int],
    polygon_id: int,
) -> PolygonData | None:
    return _single_cif_record(CifPolygon(tuple(raw_points)), image_size, polygon_id)
