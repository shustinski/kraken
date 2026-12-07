"""Portable functional cell placements in the coordinates of their parent frames."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from shapely import box

from contour.topology_evidence import CellInstance, FunctionPin


@lru_cache(maxsize=2)
def _read_pins(path: Path, signature: tuple[int, int]):
    return json.loads(path.read_text(encoding="utf-8"))


def frame_versions(path):
    if not path:
        return None
    image = Path(path)
    versions = image.parent.parent / "versions.json"
    if image.parent.name == "images" and versions.is_file():
        stat = versions.stat()
        pinned = _read_pins(versions, (stat.st_mtime_ns, stat.st_size))
        base = pinned[f"images/{image.name}"]
        cif = pinned.get(f"vectors/{image.stem}.cif")
        return base["version_id"], cif["version_id"] if cif is not None else ""
    return None


def frame_identity(path):
    pair = frame_versions(path)
    if pair:
        return "/".join(pair)
    return str(Path(path).resolve()) if path else None


def encode_catalog(functions, placements, ports):
    frames = {
        frame: {
            "cells": [
                {
                    "template": c.template,
                    "instance": c.instance,
                    "bounds": c.bounds.bounds,
                    "orientation": c.orientation,
                }
                for c in cells
            ],
            "pins": [asdict(p) for p in ports.get(frame, ())],
        }
        for frame, cells in placements.items()
    }
    return json.dumps(
        {"version": 1, "functions": functions, "frames": frames}, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def decode_catalog(data):
    payload = json.loads(data)
    if payload["version"] != 1:
        raise ValueError("Неизвестная версия библиотеки элементов")
    functions = payload["functions"]
    if not isinstance(functions, dict) or not all(isinstance(s, str) and s.strip() for s in functions.values()):
        raise ValueError("У образца отсутствует описание функции")
    placed, ports = defaultdict(list), defaultdict(list)
    for frame, items in payload["frames"].items():
        names = set()
        for item in items["cells"]:
            template, name, bounds = item["template"], item["instance"], item["bounds"]
            if (
                template not in functions
                or not name
                or name in names
                or len(bounds) != 4
                or not all(math.isfinite(v) for v in bounds)
                or bounds[0] >= bounds[2]
                or bounds[1] >= bounds[3]
            ):
                raise ValueError("Некорректный экземпляр элемента")
            names.add(name)
            orientation = item.get("orientation")
            if orientation not in (None, *(f"{m}r{a}" for m in ("", "mirror_") for a in (0, 90, 180, 270))):
                raise ValueError("Недопустимая ориентация элемента")
            placed[frame].append(CellInstance(template, name, box(*bounds), orientation))
        for p in items["pins"]:
            if (
                p["instance"] not in names
                or not p["name"]
                or p["role"] not in {"input", "output", "inout", "power", "ground", "unknown"}
                or p["layer"] not in {"M1", "M2"}
                or len(p["xy"]) != 2
                or not all(map(math.isfinite, p["xy"]))
            ):
                raise ValueError("Некорректный вывод элемента")
            ports[frame].append(FunctionPin(p["instance"], p["name"], p["role"], p["layer"], tuple(p["xy"])))
    return functions, placed, ports
