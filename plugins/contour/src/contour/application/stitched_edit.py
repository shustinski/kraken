"""Registered local edits exported as an atomic, versioned CIF change set."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from kraken_manager.domain.stitch_plan import LayerStitchRevision, TilePlacement
from kraken_manager.infrastructure.stitching import VerifiedTileSources, pixel_transform
from shapely import box, shortest_line, union_all
from shapely.affinity import affine_transform, translate
from shapely.geometry import Polygon, mapping

from contour.domain import PolygonData, compute_polygon_metrics
from contour.graphics.brush_vector import shapely_to_polygon_data_list
from contour.graphics.tool_mode_logic import is_via_polygon
from contour.serializers_parts.load_polygons_cif import load_polygons_cif
from contour.serializers_parts.save_polygons_cif import save_polygons_cif


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _project(shape, matrix):
    return affine_transform(shape, (matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]))


def _families(records):
    holes = {}
    roots = {item.id for item in records if not item.is_hole}
    for item in records:
        if item.is_hole:
            if item.parent_id not in roots:
                raise ValueError(f"Вырез без родительского полигона: {item.id}")
            holes.setdefault(item.parent_id, []).append(item.points)
    result = {}
    for item in records:
        if item.is_hole or is_via_polygon(item):
            continue
        polygon = Polygon(item.points, holes.get(item.id, []))
        if not polygon.is_valid or polygon.is_empty:
            raise ValueError(f"Некорректный контур металла: {item.id}")
        result[item.id] = polygon
    return result


def _via_record(key, shape):
    points = list(shape.exterior.coords)[:-1]
    area, perimeter, bbox = compute_polygon_metrics(points)
    return PolygonData(
        id=key,
        points=points,
        shape_hint="box",
        category="via",
        area=area,
        perimeter=perimeter,
        bbox=bbox,
        _points_normalized=True,
    )


def _exact_cif_box(shape, tile):
    bounds = tuple(round(v) for v in shape.bounds)
    rectangle = box(*bounds)
    if rectangle.area == 0 or shape.hausdorff_distance(rectangle) > 1e-6 or abs(shape.area - rectangle.area) > 1e-6:
        raise ValueError(
            f"Кадр {tile.catalog_xy}: CIF B требует целочисленный прямоугольник по осям кадра; "
            "часть площадки после поворота или обрезки не представима без искажения."
        )
    return rectangle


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
        inverse = np.linalg.inv(self.matrix)
        addition = _project(added.intersection(self.footprint), inverse)
        removal = _project(removed.intersection(self.footprint), inverse)
        changed = {
            key
            for key, shape in self.families.items()
            if addition.intersects(shape) or removal.intersection(shape).area > 0
        }
        obsolete = {key for key, scene_id in self.via_ids.items() if scene_id in removed_vias}
        obsolete.update(changed)
        keep = [r for r in self.records if r.id not in obsolete and r.parent_id not in changed]
        new = union_all([addition, *(self.families[key].difference(removal) for key in changed)])
        replacements = shapely_to_polygon_data_list(new)
        offset = max((r.id for r in self.records), default=0)
        for item in replacements:
            item.id += offset
            if item.parent_id is not None:
                item.parent_id += offset
        offset += len(replacements)
        return [*keep, *replacements, *(_via_record(offset + i, shape) for i, shape in enumerate(via_pieces, 1))]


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
            if not np.isfinite(matrix).all() or np.linalg.cond(matrix[:2, :2]) > 1e6:
                raise ValueError("Вырожденное преобразование кадра")
            if xy is None or xy in poses:
                raise ValueError("Для каждого кадра нужны однозначные координаты каталога")
            # Contour's CIF writer accepts vector boundaries from zero through width and height.
            poses[xy] = (tile, matrix, _project(box(0, 0, tile.width, tile.height), matrix))
        if active_xy not in poses or len(poses) < 2:
            raise ValueError("Для межкадровой правки нужны текущий и соседний кадры в плане")
        active = poses[active_xy][2]
        if neighbor_xy is None:
            neighbor_xy = min(
                (xy for xy in poses if xy != active_xy),
                key=lambda xy: (active.distance(poses[xy][2]), active.centroid.distance(poses[xy][2].centroid), xy),
            )
        if neighbor_xy not in poses or neighbor_xy == active_xy:
            raise ValueError("Соседний кадр отсутствует в плане")
        neighbor = poses[neighbor_xy][2]
        seam = active.intersection(neighbor)
        centre = seam.centroid if not seam.is_empty else shortest_line(active, neighbor).centroid
        x1, y1, x2, y2 = active.union(neighbor).bounds
        left = max(math.floor(x1), math.floor(centre.x - window_size / 2))
        top = max(math.floor(y1), math.floor(centre.y - window_size / 2))
        right, bottom = min(math.ceil(x2), left + window_size), min(math.ceil(y2), top + window_size)
        self.origin, self.size = (left, top), (right - left, bottom - top)
        window = box(left, top, right, bottom)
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
            for shape in families.values():
                clipped = _project(shape, matrix).intersection(window)
                if clipped.area:
                    local.append(translate(clipped, xoff=-left, yoff=-top))
        if len(self.sources) < 2:
            raise ValueError("Выбранная область не пересекает два зарегистрированных кадра")
        self.initial = shapely_to_polygon_data_list(union_all(local))
        self.baseline = union_all(list(_families(self.initial).values()))
        self.baseline_vias = {}
        visible_ids = {}
        next_id = max((r.id for r in self.initial), default=0) + 1
        for source in self.sources:
            for record in source.records:
                if not is_via_polygon(record):
                    continue
                global_shape = _project(Polygon(record.points), source.matrix)
                if global_shape.intersection(window).area == 0:
                    continue
                signature = global_shape.normalize().wkb
                key = visible_ids.get(signature)
                if key is None:
                    key = next_id
                    next_id += 1
                    visible_ids[signature] = key
                    local_shape = translate(global_shape, xoff=-left, yoff=-top)
                    self.initial.append(_via_record(key, local_shape))
                    self.baseline_vias[key] = local_shape
                source.via_ids[record.id] = key

    def raster(self):
        """One bounded RGB region, decoding one verified source at a time."""
        loader = VerifiedTileSources({s.tile.calibration.artifact.version_id: s.image for s in self.sources})
        w, h = self.size
        sums = np.zeros((h, w, 3), dtype=np.float64)
        counts = np.zeros((h, w), dtype=np.int32)
        for source in self.sources:
            data = loader(source.tile)
            matrix = source.matrix[:2, :].copy()
            matrix[:, 2] -= self.origin
            warped = cv2.warpAffine(data, matrix, self.size, borderMode=cv2.BORDER_REPLICATE)
            mask = (
                cv2.warpAffine(np.ones(data.shape[:2], dtype=np.uint8), matrix, self.size, flags=cv2.INTER_NEAREST) != 0
            )
            sums[mask] += warped[mask]
            counts[mask] += 1
        return np.rint(sums / np.maximum(counts[..., None], 1)).astype(np.uint8)

    def export(self, polygons, parent):
        """Publish all affected CIFs and their shared registered edit in one directory rename."""
        if _digest(self.plan_path) != self.plan_hash or any(_digest(s.cif) != s.digest for s in self.sources):
            raise ValueError("План или исходный CIF изменился во время редактирования")
        edited = union_all(list(_families(polygons).values()))
        left, top = self.origin
        added = translate(edited.difference(self.baseline), xoff=left, yoff=top)
        removed = translate(self.baseline.difference(edited), xoff=left, yoff=top)
        delta = added.union(removed)
        vias = {p.id: Polygon(p.points) for p in polygons if is_via_polygon(p)}
        if any(shape.is_empty or not shape.is_valid for shape in vias.values()):
            raise ValueError("Некорректная геометрия перехода")
        removed_vias = {
            key for key, shape in self.baseline_vias.items() if key not in vias or not shape.equals(vias[key])
        }
        added_vias = {
            key: translate(shape, xoff=left, yoff=top)
            for key, shape in vias.items()
            if key not in self.baseline_vias or key in removed_vias
        }
        if delta.is_empty and not removed_vias and not added_vias:
            raise ValueError("Нет изменений для экспорта")
        covered = union_all([s.footprint for s in self.sources])
        if any(shape.difference(covered).area > 1e-6 for shape in (added, *added_vias.values())):
            raise ValueError("Часть правки вне зарегистрированных кадров")
        frames = []
        version = Path(parent) / f"stitch-{self.plan.revision}-{uuid4().hex}"
        with tempfile.TemporaryDirectory(dir=parent, prefix=".stitch-edit-") as work:
            stage = Path(work) / "version"
            stage.mkdir()
            for source in self.sources:
                tile = source.tile
                via_pieces = []
                via_keys = []
                for key, shape in added_vias.items():
                    piece = shape.intersection(source.footprint)
                    if piece.area > 1e-9:
                        via_pieces.append(_exact_cif_box(_project(piece, np.linalg.inv(source.matrix)), tile))
                        via_keys.append(key)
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
