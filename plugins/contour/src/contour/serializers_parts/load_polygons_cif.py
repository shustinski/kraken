"""serializers: load polygons cif."""

from __future__ import annotations

from pathlib import Path

from contour.domain import PolygonData
from contour.i18n import tr
from contour.serializers_parts.cif_box_primitive_polygon import _cif_primitives_to_polygons
from contour.serializers_parts.cif_paint_mask_ring import _ensure_cif_paint_rings
from contour.serializers_parts.cv_object_polygon import (
    _cache_cif_parse_result,
    _cif_parse_cache_key,
)
from contour.serializers_parts.module_state import (
    _CIF_PARSE_CACHE,
    _CIF_PARSE_CACHE_LOCK,
)
from contour.serializers_parts.recover_cut_hole_topology import _recover_cut_hole_topology


def _load_polygons_cif_via_klayout(
    cif_path: Path,
    *,
    text: str | None = None,
) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]] | None:
    from ..infrastructure.cif_klayout_reader import klayout_cif_reader_enabled, load_cif_primitives_klayout

    if not klayout_cif_reader_enabled():
        return None

    parsed = load_cif_primitives_klayout(cif_path, text=text)
    return _cif_primitives_to_polygons(cif_path, parsed.primitives)


def _load_polygons_cif_via_opencif(
    cif_path: Path,
) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]] | None:
    from ..infrastructure.cif_opencif import (
        load_cif_primitives,
        opencif_loader_available,
        opencif_use_enabled,
    )

    if not opencif_use_enabled() or not opencif_loader_available():
        return None

    parsed = load_cif_primitives(cif_path)
    if parsed is None:
        return None
    if parsed.status == "cant_open":
        return None

    return _cif_primitives_to_polygons(cif_path, parsed.primitives)


def load_polygons_cif(path: str | Path) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]]:
    from contour.serializers_parts.cif_box_polygon import (
        _cif_cutout_display_requested,
        _read_cif_text,
    )

    cif_path = Path(path)
    cache_key = _cif_parse_cache_key(cif_path)
    if cache_key is not None:
        with _CIF_PARSE_CACHE_LOCK:
            cached = _CIF_PARSE_CACHE.get(cache_key)
        if cached is not None:
            image_name, image_size, polygons = cached
            return image_name, image_size, [polygon.clone() for polygon in polygons]

    text = _read_cif_text(cif_path)
    cutout_display = _cif_cutout_display_requested(cif_path, text=text)
    klayout_payload = _load_polygons_cif_via_klayout(cif_path, text=text)
    if klayout_payload is not None:
        image_name, image_size, polygons = klayout_payload
        polygons = _recover_cut_hole_topology(polygons, image_size, cutout_display=cutout_display)
        _ensure_cif_paint_rings(polygons)
        if cache_key is not None:
            _cache_cif_parse_result(cache_key, image_name, image_size, polygons)
        return image_name, image_size, polygons

    opencif_payload = _load_polygons_cif_via_opencif(cif_path)
    if opencif_payload is not None:
        image_name, image_size, polygons = opencif_payload
        polygons = _recover_cut_hole_topology(polygons, image_size, cutout_display=cutout_display)
        _ensure_cif_paint_rings(polygons)
        if cache_key is not None:
            _cache_cif_parse_result(cache_key, image_name, image_size, polygons)
        return image_name, image_size, polygons

    image_name, image_size, polygons = _polygons_from_cif_text(text, cif_path=cif_path)

    polygons = _recover_cut_hole_topology(polygons, image_size, cutout_display=cutout_display)
    _ensure_cif_paint_rings(polygons)
    if cache_key is not None:
        _cache_cif_parse_result(cache_key, image_name, image_size, polygons)
    return image_name, image_size, polygons


def load_polygons_cif_text(
    text: str, *, name: str = "vector.cif"
) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]]:
    """Parse CIF from text without reading the file system.

    Used when CIF labels are streamed over HTTP and parsed straight into the
    in-memory overlay cache. Mirrors :func:`load_polygons_cif` minus the on-disk
    backends and the file-backed parse cache; ``name`` is only a logical label
    for error reporting.
    """

    from contour.serializers_parts.cif_box_polygon import _cif_cutout_display_requested

    cif_path = Path(name)
    cutout_display = _cif_cutout_display_requested(cif_path, text=text)
    klayout_payload = _load_polygons_cif_via_klayout(cif_path, text=text)
    if klayout_payload is not None:
        image_name, image_size, polygons = klayout_payload
        polygons = _recover_cut_hole_topology(polygons, image_size, cutout_display=cutout_display)
        _ensure_cif_paint_rings(polygons)
        return image_name, image_size, polygons

    image_name, image_size, polygons = _polygons_from_cif_text(text, cif_path=cif_path)
    polygons = _recover_cut_hole_topology(polygons, image_size, cutout_display=cutout_display)
    _ensure_cif_paint_rings(polygons)
    return image_name, image_size, polygons


def _polygons_from_cif_text(
    text: str, *, cif_path: Path
) -> tuple[str | None, tuple[int, int] | None, list[PolygonData]]:
    """Read the legacy line-based CIF dialect with the native decoder."""
    from contour._native import backend

    return backend.cif_simple_records(text, PolygonData, tr("cif_size_header_missing", path=cif_path))
