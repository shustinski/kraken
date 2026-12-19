"""Registered overlap observations from the pinned Kraken selection package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from kraken_manager.domain.stitch_plan import LayerStitchRevision
from kraken_manager.infrastructure.stitching import pixel_transform
from shapely import box

from contour._native import backend
from contour.serializers_parts.load_polygons_cif import load_polygons_cif
from contour.topology_evidence import GeometryObservation


def overlap_observations(frame, cancelled):
    from .topology_inspection import geometry_layers

    image = Path(frame)
    if image.parent.name != "images":
        return []
    root = image.parent.parent
    metadata = root / "versions.json"
    stitch = root / "stitch.json"
    if not metadata.is_file() or not stitch.is_file():
        return []
    plan = LayerStitchRevision.from_dict(json.loads(stitch.read_text(encoding="utf-8")))
    versions = json.loads(metadata.read_text(encoding="utf-8"))
    anchor = versions.get(f"images/{image.name}")
    if anchor is None:
        raise ValueError(f"{image.name}: нет зарегистрированной версии исходника")
    current = next(
        (
            t
            for t in plan.tiles
            if t.calibration.artifact.version_id == anchor["version_id"]
            and t.calibration.artifact.sha256 == anchor["sha256"]
        ),
        None,
    )
    if current is None or not plan.ready:
        raise ValueError("Сшивка не соответствует загруженной версии кадра")
    reference = next(t for t in plan.tiles if t.frame_id == plan.reference_frame_id)
    active_inverse = backend.inspection_inverse(pixel_transform(current, reference))
    bounds = box(-0.5, -0.5, current.width - 0.5, current.height - 0.5)
    observations = []
    for tile in plan.tiles:
        if cancelled():
            break
        if tile is current or tile.catalog_xy is None:
            continue
        x, y = tile.catalog_xy
        relative = f"vectors/{x}_{y}.cif"
        if relative not in versions:
            continue
        transform, footprint = backend.inspection_neighbor_transform(
            active_inverse, pixel_transform(tile, reference), (tile.width, tile.height)
        )
        if not backend.inspection_overlap(bounds, footprint):
            continue
        path = root / relative
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != versions[relative]["sha256"]:
            raise ValueError(f"{path.name}: соседний CIF изменён после выдачи")
        _, dimensions, polygons = load_polygons_cif(path)
        if dimensions and tuple(dimensions) != (tile.width, tile.height):
            raise ValueError(f"{path.name}: размер CIF расходится со сшивкой")
        layers = backend.inspection_project_layers(geometry_layers(polygons, "M1"), transform)
        observations.append(GeometryObservation(f"{x}_{y}.cif", layers, footprint))
    return observations
