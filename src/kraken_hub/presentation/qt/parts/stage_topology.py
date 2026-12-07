"""Stage immutable inputs for the geometry editor outside the GUI thread."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory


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
