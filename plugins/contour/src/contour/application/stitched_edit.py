"""Registered local edits exported as an atomic, versioned CIF change set."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np
from kraken_manager.domain.stitch_plan import LayerStitchRevision, TilePlacement
from kraken_manager.infrastructure.stitching import VerifiedTileSources, pixel_transform
from shapely import box
from shapely.affinity import translate
from shapely.geometry import Polygon, mapping

from contour._native import backend as _native
from contour.serializers_parts.load_polygons_cif import load_polygons_cif
from contour.serializers_parts.save_polygons_cif import save_polygons_cif


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _project(shape, matrix):
    return _native.stitched_project(shape, matrix)


def _families(records):
    return _native.stitched_families(records)


def _via_record(key, shape):
    return _native.stitched_via_record(key, shape)


def _exact_cif_box(shape, tile):
    return _native.stitched_exact_box(shape, tile.catalog_xy)


@dataclass
class _Source:
    tile: TilePlacement
    image: Path
    cif: Path
    digest: str
    version_id: str | None
    layer: str
    matrix: np.ndarray
    footprint: Polygon
    records: list
    families: dict
    has_rotated_boxes: bool
    via_ids: dict[int, int] = field(default_factory=dict)

    def apply(self, added, removed, removed_vias, via_pieces):
        return _native.stitched_apply(self, added, removed, removed_vias, via_pieces)


class StitchedRegion:
    """Bounded reference-grid editing region; original data is read-only."""

    def __init__(self, plan_path, images, cifs, active_xy, neighbor_xy=None, *, window_size=2048):
        if not 1 <= window_size <= 4096:
            raise ValueError("Размер области редактирования должен быть от 1 до 4096 пикселей")
        self.plan_path = Path(plan_path)
        payload = self.plan_path.read_bytes()
        self.plan_hash = hashlib.sha256(payload).hexdigest()
        plan = self.plan = LayerStitchRevision.from_dict(json.loads(payload))
        if not plan.ready:
            raise ValueError("Преобразования кадров не рассчитаны")
        ref = next(t for t in plan.tiles if t.frame_id == plan.reference_frame_id)
        poses = {}
        for tile in plan.tiles:
            xy = tile.catalog_xy
            if xy not in images:
                continue
            matrix = pixel_transform(tile, ref)
            _native.stitched_validate_matrix(matrix)
            if xy is None or xy in poses:
                raise ValueError("Для каждого кадра нужны однозначные координаты каталога")
            # Contour's CIF writer accepts vector boundaries from zero through width and height.
            poses[xy] = (tile, matrix, _project(box(0, 0, tile.width, tile.height), matrix))
        if active_xy not in poses or len(poses) < 2:
            raise ValueError("Для межкадровой правки нужны текущий и соседний кадры в плане")
        self.origin, self.size, window = _native.stitched_window(poses, active_xy, neighbor_xy, window_size)
        self.sources = []
        local = []
        pins_path = self.plan_path.with_name("versions.json")
        pins = json.loads(pins_path.read_text(encoding="utf-8")) if pins_path.is_file() else None
        for xy, (tile, matrix, footprint) in poses.items():
            if window.intersection(footprint).area == 0:
                continue
            if xy not in images or xy not in cifs:
                raise ValueError(f"Нужны изображение и исходный CIF кадра {xy}")
            image, cif = Path(images[xy]), Path(cifs[xy])
            digest = _digest(cif)
            version_id = None
            if pins is not None:
                for path, group, expected in (
                    (image, "images", tile.calibration.artifact.sha256),
                    (cif, "vectors", digest),
                ):
                    pin = pins.get(f"{group}/{path.name}")
                    if not pin or pin.get("sha256") != expected or not pin.get("version_id"):
                        raise ValueError(f"Файл не соответствует закрепленной версии: {path.name}")
                    if group == "vectors":
                        version_id = pin["version_id"]
                    elif tile.calibration.artifact.version_id != pin["version_id"]:
                        raise ValueError(f"Версия изображения не соответствует регистрации: {path.name}")
            _, size, records = load_polygons_cif(cif)
            if size is not None and size != (tile.width, tile.height):
                raise ValueError(f"Размер CIF кадра {xy} не совпадает с регистрацией")
            raw = cif.read_bytes()
            names = set(re.findall(rb"(?:^|;)\s*L\s+([^;\s]+)\s*;", raw, re.M))
            rotated = any(len(payload.split()) > 4 for payload in re.findall(rb"(?:^|;)\s*B\s+([^;]+);", raw, re.M))
            if len(names) != 1 or _digest(cif) != digest:
                raise ValueError(f"Нужен стабильный однослойный CIF кадра {xy}")
            families = _families(records)
            self.sources.append(
                _Source(
                    tile,
                    image,
                    cif,
                    digest,
                    version_id,
                    names.pop().decode("ascii"),
                    matrix,
                    footprint,
                    records,
                    families,
                    rotated,
                )
            )
            local.extend(_native.stitched_clip_families(families, matrix, window, self.origin))
        if len(self.sources) < 2:
            raise ValueError("Выбранная область не пересекает два зарегистрированных кадра")
        self.initial, self.baseline, self.baseline_vias = _native.stitched_initial(
            local, self.sources, window, self.origin
        )

    def raster(self):
        """One bounded RGB region, decoding one verified source at a time."""
        loader = VerifiedTileSources({s.tile.calibration.artifact.version_id: s.image for s in self.sources})
        w, h = self.size
        sums = np.zeros((h, w, 3), dtype=np.float64)
        counts = np.zeros((h, w), dtype=np.int32)
        for source in self.sources:
            data = loader(source.tile)
            _native.stitched_accumulate(data, source.matrix, self.origin, self.size, sums, counts)
        return _native.stitched_raster_result(sums, counts)

    def export(self, polygons, parent):
        """Publish all affected CIFs and their shared registered edit in one directory rename."""
        if _digest(self.plan_path) != self.plan_hash or any(_digest(s.cif) != s.digest for s in self.sources):
            raise ValueError("План или исходный CIF изменился во время редактирования")
        added, removed, delta, removed_vias, added_vias = _native.stitched_delta(
            polygons, self.baseline, self.baseline_vias, self.origin, self.sources
        )
        left, top = self.origin
        frames = []
        version = Path(parent) / f"stitch-{self.plan.revision}-{uuid4().hex}"
        with tempfile.TemporaryDirectory(dir=parent, prefix=".stitch-edit-") as work:
            stage = Path(work) / "version"
            stage.mkdir()
            for source in self.sources:
                tile = source.tile
                via_pieces, via_keys = _native.stitched_via_pieces(added_vias, source)
                old_keys = removed_vias.intersection(source.via_ids.values())
                if not old_keys and not via_pieces and source.footprint.intersection(delta).area == 0:
                    continue
                if source.has_rotated_boxes:
                    raise ValueError(
                        f"Кадр {tile.catalog_xy}: экспорт Contour не поддерживает исходный повёрнутый CIF B."
                    )
                x, y = tile.catalog_xy
                name = f"{x}_{y}.cif"
                output = save_polygons_cif(
                    stage / name,
                    source.image.name,
                    source.apply(added, removed, removed_vias, via_pieces),
                    (tile.width, tile.height),
                    source.layer,
                )
                frames.append(
                    {
                        "frame_id": tile.frame_id,
                        "catalog_xy": [x, y],
                        "file": name,
                        "original_cif": source.cif.name,
                        "source_sha256": source.digest,
                        "sha256": _digest(output),
                        "source_version_id": source.version_id,
                        "image_version_id": tile.calibration.artifact.version_id,
                        "image_sha256": tile.calibration.artifact.sha256,
                        "added_via_ids": via_keys,
                        "removed_via_ids": sorted(old_keys),
                    }
                )
            manifest = {
                "stitch_id": self.plan.id,
                "stitch_revision": self.plan.revision,
                "plan_sha256": self.plan_hash,
                "layer_id": self.plan.layer_id,
                "reference_frame_id": self.plan.reference_frame_id,
                "frames": frames,
                "added_reference_pixels": mapping(added),
                "removed_reference_pixels": mapping(removed),
                "added_vias_reference_pixels": {str(key): mapping(shape) for key, shape in added_vias.items()},
                "removed_vias_reference_pixels": {
                    str(key): mapping(translate(self.baseline_vias[key], xoff=left, yoff=top)) for key in removed_vias
                },
            }
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stage.rename(version)
        return version
