"""Stage immutable inputs for the geometry editor outside the GUI thread."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class LayerMosaic:
    job_id: str
    plan: dict


def stage_layer_topology(service, project_id, layer_id, image_id, vector_id, *, cancelled, contour_available):
    """Resolve the populated layer independently of matrix selection and grid dimensions."""
    snapshot = service.get_multilayer_model(project_id)

    def cells(rep):
        if cancelled():
            raise CancelledError("Подготовка слоя остановлена")
        rows = service.frame_cells(project_id, layer_id, rep)
        indexed = {(c.x, c.y): c for c in rows}
        if len(indexed) != len(rows):
            raise ValueError("Одной позиции слоя соответствуют несколько кадров")
        return indexed

    frames = cells(image_id)
    if not frames:
        raise ValueError("В выбранном представлении слоя нет исходных кадров")
    vectors = cells(vector_id) if vector_id else {}
    if vectors.keys() - frames.keys():
        raise ValueError("Для части CIF слоя нет исходников в выбранном представлении изображений")
    if any(v.frame_id != frames[xy].frame_id for xy, v in vectors.items()):
        raise ValueError("Идентификаторы кадров изображений и CIF расходятся")
    images = {xy: (str(c.frame_id), str(c.artifact_version_id)) for xy, c in frames.items()}
    plans = matching_stitch_plans(snapshot, layer_id, images)
    expected = {(c.frame_id, c.artifact_version_id, c.sha256) for c in vectors.values()}
    mosaics = []
    eligible = {(p["id"], p["revision"]) for p in plans if len(p["tiles"]) == len(frames) == len(vectors)}
    # The viewer verifies the original plan fingerprint, including absent catalog coordinates.
    originals = {(p["id"], p["revision"]): p for p in snapshot["model"]["stitches"]}
    for request in reversed(snapshot["model"].get("stitch_renders", ())):
        key = request["stitch_id"], request["stitch_revision"]
        if request["state"] != "imported" or key not in eligible:
            continue
        params = json.loads(request["manifest_json"])["parameters"]
        if params.get("content_kind") == "vector" and expected == {
            (c["frame_id"], c["artifact_version_id"], c["sha256"]) for c in params.get("content_inputs", ())
        }:
            mosaics.append(LayerMosaic(request["job_id"], originals[key]))
            eligible.remove(key)
    if mosaics:
        return mosaics
    if not contour_available:
        raise ValueError("Для выбранных версий нет готовой векторной мозаики. Для просмотра кадров требуется доступ к Contour.")
    files = []
    for directory, records in (("images", frames), ("vectors", vectors)):
        for (x, y), cell in records.items():
            if cancelled():
                raise CancelledError("Подготовка слоя остановлена")
            version = service.artifact_version(project_id, cell.artifact_version_id)
            if version is None or version.sha256 != cell.sha256:
                raise ValueError(f"Недоступна версия {cell.artifact_version_id} кадра {x}, {y}")
            suffix = Path(version.filename).suffix.lower()
            if not suffix or (directory == "vectors" and suffix != ".cif"):
                raise ValueError(f"Неподдерживаемый тип файла: {version.filename}")
            files.append((f"{directory}/{x}_{y}{suffix}", version))
    return _write_stage(service, project_id, files, plans, [], cancelled)


def matching_stitch_plans(snapshot, layer_id, images):
    states = {
        (s["id"], s["revision"])
        for s in snapshot["assessment"]["stitches"]
        if s["current"] and s["geometry_status"] == "determined"
    }
    plans = {}
    coordinates = {source: xy for xy, source in images.items()}
    for plan in snapshot["model"]["stitches"]:
        if plan["layer_id"] != layer_id or (plan["id"], plan["revision"]) not in states:
            continue
        placed = set()
        tiles = []
        for tile in plan["tiles"]:
            xy = coordinates.get((tile["frame_id"], tile["calibration"]["artifact"]["version_id"]))
            if xy is not None and (tile.get("catalog_xy") is None or tuple(tile["catalog_xy"]) == xy):
                placed.add(xy)
                tile = {**tile, "catalog_xy": list(xy)}
            tiles.append(tile)
        if images and placed == images.keys():
            earlier = plans.get(plan["id"])
            if earlier is None or earlier["revision"] < plan["revision"]:
                plans[plan["id"]] = {**plan, "tiles": tiles}
    return [plans[key] for key in sorted(plans)]


def stage_topology(
    service,
    project_id,
    layer_id,
    image_id,
    vector_id,
    selection,
    *,
    cancelled: Callable[[], bool] = lambda: False,
    compare_versions: bool = False,
):
    project = service.get_project(project_id)
    if project is None:
        raise ValueError("Проект недоступен")
    files = []
    history: list[dict[str, str]] = []
    if compare_versions and len(selection) != 1:
        raise ValueError("Для сравнения версий выберите один кадр")
    images = {}
    for x, y in selection:
        if cancelled():
            raise CancelledError("Подготовка кадров остановлена")
        frame_id = str(project.frame_id_at(x, y))
        for directory, representation in (("images", image_id), ("vectors", vector_id)):
            series = [
                s
                for s in service.list_artifact_series(
                    project_id, layer_id=layer_id, representation_id=representation, frame_id=frame_id
                )
                if not s.archived and str(s.frame_id) == frame_id
            ]
            version = service.active_artifact_version(project_id, series[0].id) if len(series) == 1 else None
            if version is None:
                raise ValueError(f"Кадр {x}, {y}: требуется одна активная версия {directory}")
            suffix = Path(version.filename).suffix
            if not suffix or (directory == "vectors" and suffix.lower() != ".cif"):
                raise ValueError(f"Неподдерживаемый тип файла: {version.filename}")
            if directory == "images":
                images[x, y] = (frame_id, str(version.id))
            else:
                suffix = ".cif"
                if compare_versions:
                    for candidate in service.artifact_versions(project_id, series[0].id):
                        if candidate.id != version.id and Path(candidate.filename).suffix.lower() == ".cif":
                            relative = f"history/{len(history) + 1}.cif"
                            history.append(
                                {
                                    "path": relative,
                                    "filename": candidate.filename,
                                    "version_id": str(candidate.id),
                                    "sha256": candidate.sha256,
                                }
                            )
                            files.append((relative, candidate))
                    if not history:
                        raise ValueError("У выбранного представления есть только одна доступная версия CIF")
            files.append((f"{directory}/{x}_{y}{suffix}", version))
    if not files:
        raise ValueError("Выберите кадры для проверки")
    plans = matching_stitch_plans(service.get_multilayer_model(project_id), layer_id, images)
    return _write_stage(service, project_id, files, plans, history, cancelled)


def _write_stage(service, project_id, files, plans, history, cancelled):
    stage = TemporaryDirectory(prefix="kraken-geometry-")
    root = Path(stage.name)
    try:
        (root / "images").mkdir()
        (root / "vectors").mkdir()
        if history:
            (root / "history").mkdir()
            (root / "history.json").write_text(json.dumps(history), encoding="utf-8")
        for name, version in files:
            if cancelled():
                raise CancelledError("Подготовка кадров остановлена")
            target = root / name
            service.export_artifact_version(project_id, version, target)
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != version.sha256:
                raise ValueError(f"{name}: содержимое экспорта расходится с версией {version.id}")
        if len(plans) == 1:
            (root / "stitch.json").write_text(json.dumps(plans[0]), encoding="utf-8")
        else:
            (root / "stitch-plans.json").write_text(json.dumps(plans), encoding="utf-8")
        (root / "versions.json").write_text(
            json.dumps({name: {"version_id": str(v.id), "sha256": v.sha256} for name, v in files}), encoding="utf-8"
        )
    except BaseException:
        stage.cleanup()
        raise
    return stage
